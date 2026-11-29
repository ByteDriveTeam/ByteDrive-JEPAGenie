# 模块: src/world3d/godot_worker.gd
# 职责: 常驻 RGB 渲染进程；共用静态网格，更新刚体、绳索和布料，不运行物理。
# 配置: scene 请求中的 world3d.godot；所有输入、返回图像位于临时项目。
extends SceneTree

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
var cloth_texture_width: int
var cloth_texture_height: int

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
	quit()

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

func update_cloth(frame: Array) -> void:
	var count: int = frame[1].size()
	var vertices := PackedVector3Array()
	var indices := PackedInt32Array()
	var positions := PackedFloat32Array()
	var normals := PackedFloat32Array()
	if position_texture==null:
		cloth_texture_width=mini(count,1024)
		cloth_texture_height=ceili(float(count)/cloth_texture_width)
	positions.resize(cloth_texture_width*cloth_texture_height*4)
	normals.resize(positions.size())
	var lower := Vector3(INF,INF,INF)
	var upper := -lower
	for index in count:
		var point := Vector3(frame[0][3*index],frame[0][3*index+1],frame[0][3*index+2])
		lower=lower.min(point)
		upper=upper.max(point)
		for axis in 3:
			positions[4*index+axis]=point[axis]
			normals[4*index+axis]=frame[1][index][axis]
		positions[4*index+3]=frame[2][2*index]
		normals[4*index+3]=frame[2][2*index+1]
		if position_texture==null:
			vertices.append(point)
			indices.append(index+([0,1,-1][index%3]))
	var position_image := Image.create_from_data(cloth_texture_width,cloth_texture_height,false,Image.FORMAT_RGBAF,positions.to_byte_array())
	var normal_image := Image.create_from_data(cloth_texture_width,cloth_texture_height,false,Image.FORMAT_RGBAF,normals.to_byte_array())
	if position_texture==null:
		position_texture=ImageTexture.create_from_image(position_image)
		normal_texture=ImageTexture.create_from_image(normal_image)
		cloth_material.set_shader_parameter("vertex_positions",position_texture)
		cloth_material.set_shader_parameter("vertex_normals",normal_texture)
		cloth_material.set_shader_parameter("texture_width",cloth_texture_width)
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
	cloth.custom_aabb=AABB(lower,upper-lower).grow(0.002)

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
	if cloth!=null:
		update_cloth(frame["cloth"])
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
	for index in views.size():
		var image: Image = views[index].get_texture().get_image()
		image.convert(Image.FORMAT_RGB8)
		var file := FileAccess.open(directory.path_join("%d.rgb"%index),FileAccess.WRITE)
		if file==null:
			reply({"error":"Cannot write RGB buffer"})
			return
		file.store_buffer(image.get_data())
		file.close()
	reply({"ok":true,"gpu":gpu_info()})
