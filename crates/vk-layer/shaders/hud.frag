#version 450
layout(set = 0, binding = 0) uniform sampler2D hud_tex;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

void main() {
    // The canvas is premultiplied RGBA; blending is ONE / ONE_MINUS_SRC_ALPHA.
    out_color = texture(hud_tex, uv);
}
