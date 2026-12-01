#version 450

layout(set = 0, binding = 0) uniform Scene {
	mat4 view_projection;
	mat4 light_view_projection;
	vec4 camera_position;
	vec4 light_direction;
	vec4 light_color_intensity;
	vec4 ambient;
	uint point_light_count;
	uint spot_light_count;
	float shadow_bias;
	uint padding[3];
} scene;

layout(set = 1, binding = 0) uniform Model {
	mat4 model;
	vec4 material_albedo;
	vec4 material_specular_shininess;
} model_data;

layout(location = 0) in vec3 position;

void main() {
	gl_Position = scene.light_view_projection *
	              model_data.model *
	              vec4(position, 1.0);
}
