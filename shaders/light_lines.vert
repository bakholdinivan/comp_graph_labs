#version 450

layout(push_constant) uniform VisualPush {
	mat4 mvp;
	vec4 color;
} visual;

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 vertex_color;
layout(location = 0) out vec3 line_color;

void main() {
	gl_Position = visual.mvp * vec4(position, 1.0);
	line_color = vertex_color;
}
