#version 450

layout(set = 0, binding = 0) uniform Transform {
	mat4 model_view_projection;
	vec4 base_color;
} transform;

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 vertex_color;
layout(location = 0) out vec3 color;

void main() {
	gl_Position = transform.model_view_projection * vec4(position, 1.0);
	color = vertex_color;
}
