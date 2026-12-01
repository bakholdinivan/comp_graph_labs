#version 450

layout(push_constant) uniform VisualPush {
	mat4 mvp;
	vec4 color;
} visual;

layout(location = 0) out vec4 fragment_color;

void main() {
	fragment_color = visual.color;
}
