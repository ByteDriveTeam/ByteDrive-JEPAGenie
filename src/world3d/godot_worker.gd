# 模块: src/world3d/godot_worker.gd
# 职责: 常驻 RGB 渲染进程；共用静态网格，更新刚体、绳索和布料，不运行物理。
# 依赖: Godot RenderingServer、RenderingDevice、godot_cloth.gdshader。
# 配置: scene 请求中的 world3d.godot。
# 接口: stdin scene/frame；在临时项目读取 request.json、cloth.bin 并写入 frame.rgb。
extends SceneTree

signal batch_ready(pixels: PackedByteArray)

var directory: String
var input_thread: Thread
var scene: Node3D
var geometries: Dictionary = {}
var lamps: Array = []
var cameras: Array = []
var views: Array = []
var settings: Dictionary
var cloth: MeshInstance3D
var cloth_material: ShaderMaterial
var position_texture: ImageTexture
var normal_texture: ImageTexture
var readback_texture := RID()
var readback_size := Vector2i.ZERO

func vec(value: Array) -> Vector3:
	return Vector3(value[0],value[1],value[2])

func basis_rows(rows: Array) -> Basis:
	return Basis(Vector3(rows[0][0],rows[1][0],rows[2][0]),Vector3(rows[0][1],rows[1][1],rows[2][1]),Vector3(rows[0][2],rows[1][2],rows[2][2]))

func pose(node: Node3D,position: Array,rotation: Array) -> void:
	node.transform=Transform3D(basis_rows(rotation),vec(position))

func gpu_info() -> Dictionary:
	return {"backend":RenderingServer.get_current_rendering_driver_name(),"method":RenderingServer.get_current_rendering_method(),"device":RenderingServer.get_video_adapter_name()}

func reply(values: Dictionary) -> void:
	print("3DWS_GODOT ",JSON.stringify(values))

func _initialize() -> void:
	directory=OS.get_cmdline_user_args()[0]
	call_deferred("start")

func start() -> void:
	DisplayServer.window_set_flag(DisplayServer.WINDOW_FLAG_NO_FOCUS,true)
	reply({"version":Engine.get_version_info()["string"],"gpu":gpu_info()})
	input_thread=Thread.new()
	input_thread.start(read_requests)

func read_requests() -> void:
	# stdin 在独立线程等候，主线程仍能处理窗口消息和 GPU 绘制。
	while true:
		var command := OS.read_string_from_stdin()
		if command.is_empty():
			call_deferred("stop")
			return
		call_deferred("handle_request",command.strip_edges())

func stop() -> void:
	input_thread.wait_to_finish()
	RenderingServer.call_on_render_thread(finish_rendering)

func finish_rendering() -> void:
	if readback_texture.is_valid():
		RenderingServer.get_rendering_device().free_rid(readback_texture)
	call_deferred("quit")

func handle_request(command: String) -> void:
	var parser := JSON.new()
	var error := parser.parse(FileAccess.get_file_as_string(directory.path_join("request.json")))
	if error!=OK:
		reply({"error":"Invalid render request: "+parser.get_error_message()})
		return
	if command=="scene":
		build_scene(parser.data)
		reply({"ok":true})
	elif command=="frame":
		await render_frame(parser.data)
	else:
		reply({"error":"Unknown render command: "+command})

func make_mesh(description: Array) -> ArrayMesh:
	var vertices := PackedVector3Array()
	var normals := PackedVector3Array()
	var indices := PackedInt32Array()
	for face in description[1].size():
		var triangle: Array = description[1][face]
		# Godot 使用顺时针正面；角点法线仍取 MuJoCo/Blender 的朝外方向。
		for corner in [0,2,1]:
			indices.append(vertices.size())
			vertices.append(vec(description[0][triangle[corner]]))
			normals.append(vec(description[2][face*3+corner]))
	var arrays: Array = []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX]=vertices
	arrays[Mesh.ARRAY_NORMAL]=normals
	arrays[Mesh.ARRAY_INDEX]=indices
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arrays)
	return mesh

func build_scene(source: Dictionary) -> void:
	for view in views:
		view.free()
	views.clear()
	cameras.clear()
	lamps.clear()
	geometries.clear()
	cloth=null
	position_texture=null
	normal_texture=null
	if scene!=null:
		scene.free()
	root.world_3d=World3D.new()
	scene=Node3D.new()
	root.add_child(scene)
	settings=source["settings"]
	var environment := WorldEnvironment.new()
	environment.environment=Environment.new()
	environment.environment.background_mode=Environment.BG_COLOR
	environment.environment.background_color=Color.BLACK
	environment.environment.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	environment.environment.ambient_light_energy=0.0
	environment.environment.reflected_light_source=2
	environment.environment.tonemap_mode=Environment.TONE_MAPPER_LINEAR
	scene.add_child(environment)
	var meshes: Dictionary = {}
	for key in source["meshes"]:
		meshes[key]=make_mesh(source["meshes"][key])
	var roughness := {"table":0.72,"arm":0.31,"finger":0.48,"fabric":0.79,"object":0.48}
	for item in source["geoms"]:
		var node := Node3D.new()
		scene.add_child(node)
		var instance := MeshInstance3D.new()
		match item["kind"]:
			"mesh":
				instance.mesh=meshes[item["mesh"]]
			"box":
				var box := BoxMesh.new()
				box.size=Vector3(2,2,2)
				instance.mesh=box
			"sphere":
				var sphere := SphereMesh.new()
				sphere.radius=1.0
				sphere.height=2.0
				sphere.radial_segments=28
				sphere.rings=16
				instance.mesh=sphere
			"cylinder":
				var cylinder := CylinderMesh.new()
				cylinder.top_radius=1.0
				cylinder.bottom_radius=1.0
				cylinder.height=2.0
				cylinder.radial_segments=28
				instance.mesh=cylinder
				instance.rotation.x=PI/2
		var material := StandardMaterial3D.new()
		var rgba: Array = item["rgba"]
		material.albedo_color=Color(rgba[0],rgba[1],rgba[2],1.0)
		material.roughness=roughness[item["style"]]
		if item["style"]=="arm":
			material.metallic=0.30
		instance.material_override=material
		node.add_child(instance)
		geometries[item["id"]]=node
	if source["cloth"]!=null:
		cloth=MeshInstance3D.new()
		scene.add_child(cloth)
		cloth_material=ShaderMaterial.new()
		var shader := Shader.new()
		shader.code=FileAccess.get_file_as_string("res://godot_cloth.gdshader")
		cloth_material.shader=shader
		var rgba: Array = source["cloth"][1]
		cloth_material.set_shader_parameter("base_color",Color(rgba[0],rgba[1],rgba[2],1.0))
		cloth.material_override=cloth_material
	for light in source["lights"]:
		var lamp := DirectionalLight3D.new()
		lamp.light_energy=settings["light_energy_scale"]*4.5*(light["diffuse"][0]+light["diffuse"][1]+light["diffuse"][2])/3.0
		lamp.light_angular_distance=settings["shadow_angle_deg"] if light["shadow"] else 0.0
		lamp.shadow_enabled=light["shadow"]
		lamp.directional_shadow_max_distance=settings["shadow_distance_m"]
		lamp.directional_shadow_pancake_size=settings["shadow_pancake_size_m"]
		lamp.shadow_bias=settings["shadow_bias"]
		lamp.shadow_normal_bias=settings["shadow_normal_bias"]
		scene.add_child(lamp)
		lamps.append(lamp)

func update_cloth(frame: Dictionary) -> bool:
	var width: int = frame["width"]
	var height: int = frame["height"]
	var bytes_per_texture := width * height * 16
	var data := FileAccess.get_file_as_bytes(directory.path_join("cloth.bin"))
	if data.size() != bytes_per_texture * 2:
		return false
	var positions := data.slice(0, bytes_per_texture)
	var position_image := Image.create_from_data(width, height, false, Image.FORMAT_RGBAF, positions)
	var normal_image := Image.create_from_data(width, height, false, Image.FORMAT_RGBAF, data.slice(bytes_per_texture))
	if position_texture==null:
		position_texture=ImageTexture.create_from_image(position_image)
		normal_texture=ImageTexture.create_from_image(normal_image)
		cloth_material.set_shader_parameter("vertex_positions",position_texture)
		cloth_material.set_shader_parameter("vertex_normals",normal_texture)
		cloth_material.set_shader_parameter("texture_width",width)
		var count: int = frame["count"]
		var values := positions.to_float32_array()
		var vertices := PackedVector3Array()
		vertices.resize(count)
		for index in count:
			var offset := index * 4
			vertices[index] = Vector3(values[offset], values[offset + 1], values[offset + 2])
		var indices := PackedInt32Array()
		indices.resize(count)
		for index in range(0, count, 3):
			indices[index] = index
			indices[index + 1] = index + 2
			indices[index + 2] = index + 1
		var arrays: Array = []
		arrays.resize(Mesh.ARRAY_MAX)
		arrays[Mesh.ARRAY_VERTEX]=vertices
		arrays[Mesh.ARRAY_INDEX]=indices
		var mesh := ArrayMesh.new()
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arrays)
		cloth.mesh=mesh
	else:
		position_texture.update(position_image)
		normal_texture.update(normal_image)
	var lower := vec(frame["lower"])
	var upper := vec(frame["upper"])
	cloth.custom_aabb=AABB(lower,upper-lower).grow(0.002)
	return true

func copy_view_targets(textures: Array[RID], size: Vector2i) -> PackedByteArray:
	# 在渲染线程复制原始纹素，保留原有颜色编码和透明像素的 RGB。
	var device := RenderingServer.get_rendering_device()
	var combined := Vector2i(size.x, size.y * textures.size())
	var limit := device.limit_get(RenderingDevice.LIMIT_MAX_TEXTURE_SIZE_2D)
	if maxi(combined.x, combined.y) > limit:
		return PackedByteArray()
	var sources: Array[RID] = []
	for texture in textures:
		var source := RenderingServer.texture_get_rd_texture(texture)
		if not device.texture_is_valid(source):
			return PackedByteArray()
		var spec := device.texture_get_format(source)
		if (spec.format != RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
				or spec.samples != RenderingDevice.TEXTURE_SAMPLES_1
				or not (spec.usage_bits & RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT)):
			return PackedByteArray()
		sources.append(source)
	if combined != readback_size:
		if readback_texture.is_valid():
			device.free_rid(readback_texture)
		var spec := RDTextureFormat.new()
		spec.width = combined.x
		spec.height = combined.y
		spec.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
		spec.usage_bits = RenderingDevice.TEXTURE_USAGE_CAN_COPY_TO_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
		readback_texture = device.texture_create(spec, RDTextureView.new())
		readback_size = combined if readback_texture.is_valid() else Vector2i.ZERO
		if not readback_texture.is_valid():
			return PackedByteArray()
	for index in sources.size():
		var error := device.texture_copy(sources[index], readback_texture, Vector3.ZERO,
			Vector3(0, index * size.y, 0), Vector3(size.x, size.y, 1), 0, 0, 0, 0)
		if error != OK:
			return PackedByteArray()
	return device.texture_get_data(readback_texture, 0)

func batch_rgb() -> PackedByteArray:
	if views.size() < 2 or RenderingServer.get_current_rendering_driver_name() != "vulkan":
		return PackedByteArray()
	var size: Vector2i = views[0].size
	var textures: Array[RID] = []
	for view in views:
		if view.size != size:
			return PackedByteArray()
		textures.append(view.get_texture().get_rid())
	RenderingServer.call_on_render_thread(func():
		call_deferred("emit_signal", "batch_ready", copy_view_targets(textures, size))
	)
	var data: PackedByteArray = await batch_ready
	var height := size.y * textures.size()
	if data.size() != size.x * height * 4:
		return PackedByteArray()
	var image := Image.create_from_data(size.x, height, false, Image.FORMAT_RGBA8, data)
	image.convert(Image.FORMAT_RGB8)
	return image.get_data()

func write_rgb() -> bool:
	var pixels: PackedByteArray = await batch_rgb()
	var file := FileAccess.open(directory.path_join("frame.rgb"), FileAccess.WRITE)
	if file == null:
		return false
	if pixels.is_empty():
		for view in views:
			var image: Image = view.get_texture().get_image()
			if image == null or image.get_size() != view.size:
				file.close()
				return false
			image.convert(Image.FORMAT_RGB8)
			file.store_buffer(image.get_data())
	else:
		file.store_buffer(pixels)
	file.flush()
	var error := file.get_error()
	file.close()
	return error == OK

func ensure_views(calibrations: Array) -> void:
	while views.size()>calibrations.size():
		views.pop_back().free()
		cameras.pop_back()
	for index in calibrations.size():
		if index>=views.size():
			var view := SubViewport.new()
			view.world_3d=root.world_3d
			view.transparent_bg=true
			view.msaa_3d={0:Viewport.MSAA_DISABLED,2:Viewport.MSAA_2X,4:Viewport.MSAA_4X,8:Viewport.MSAA_8X}[int(settings["msaa_samples"])]
			view.use_taa=settings["taa"]
			view.render_target_update_mode=SubViewport.UPDATE_DISABLED
			root.add_child(view)
			var camera := Camera3D.new()
			camera.keep_aspect=Camera3D.KEEP_HEIGHT
			view.add_child(camera)
			camera.current=true
			views.append(view)
			cameras.append(camera)
		var calibration: Dictionary = calibrations[index]
		views[index].size=Vector2i(calibration["width"],calibration["height"])
		pose(cameras[index],calibration["camera_to_world_t"],calibration["camera_to_world_R"])
		var fov: float = rad_to_deg(2.0*atan(float(calibration["height"])/(2.0*calibration["K"][1][1])))
		cameras[index].set_perspective(fov,calibration["near"],calibration["far"])

func render_frame(frame: Dictionary) -> void:
	for item in frame["geoms"]:
		var node: Node3D = geometries[item[0]]
		pose(node,item[1],item[2])
		if item[3]!=null:
			node.scale=vec(item[3])
	if cloth!=null and not update_cloth(frame["cloth"]):
		reply({"error":"Invalid cloth texture payload"})
		return
	for index in lamps.size():
		var direction := vec(frame["light_directions"][index]).normalized()
		var up := Vector3(0,0,1) if absf(direction.z)<0.95 else Vector3(0,1,0)
		lamps[index].basis=Basis.looking_at(direction,up)
	ensure_views(frame["cameras"])
	# 冻结状态内收敛 TAA，避免上一观测的历史图像泄漏到当前状态。
	for accumulation in int(settings["taa_settle_frames"]) if settings["taa"] else 1:
		for view in views:
			view.render_target_update_mode=SubViewport.UPDATE_ONCE
		await RenderingServer.frame_post_draw
	if not await write_rgb():
		reply({"error":"Cannot read view textures or write RGB buffer"})
		return
	reply({"ok":true,"gpu":gpu_info()})
