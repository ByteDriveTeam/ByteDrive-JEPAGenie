// MuJoCo 提供带厚度的世界系布料顶点、法线和 UV；纹理只用于逐帧上传几何。
shader_type spatial;
render_mode diffuse_burley, specular_schlick_ggx;

uniform sampler2D vertex_positions : filter_nearest, repeat_disable;
uniform sampler2D vertex_normals : filter_nearest, repeat_disable;
uniform int texture_width;
uniform vec4 base_color : source_color;

void vertex() {
	ivec2 address=ivec2(VERTEX_ID % texture_width,VERTEX_ID / texture_width);
	vec4 position=texelFetch(vertex_positions,address,0);
	vec4 normal=texelFetch(vertex_normals,address,0);
	VERTEX=position.xyz;
	NORMAL=dot(normal.xyz,normal.xyz)>0.000001 ? normalize(normal.xyz) : vec3(0.0,0.0,1.0);
	UV=vec2(position.w,normal.w);
}

void fragment() {
	ALBEDO=base_color.rgb;
	ROUGHNESS=0.79;
	RIM=0.28;
	RIM_TINT=0.62;
	// 使用片元导数构造微小织纹扰动，不依赖物理网格提供切线。
	float height=0.00028*sin(UV.x*138.2301)*sin(UV.y*138.2301);
	vec3 dx=dFdx(VERTEX);
	vec3 dy=dFdy(VERTEX);
	vec3 r1=cross(dy,NORMAL);
	vec3 r2=cross(NORMAL,dx);
	float determinant=dot(dx,r1);
	vec3 perturbation=dFdx(height)*r1+dFdy(height)*r2;
	NORMAL=normalize(max(abs(determinant),0.000000001)*NORMAL-0.25*sign(determinant)*perturbation);
}
