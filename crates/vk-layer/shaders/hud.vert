#version 450
// One quad: rect = (x, y, width, height) in a y-up rectangle (fraction of the
// viewport). Vulkan's NDC has +y pointing down, so the y component is negated
// here; uv keeps its origin at the top-left of the HUD canvas.
layout(push_constant) uniform PC {
    vec4 rect;
} pc;
layout(location = 0) out vec2 uv;

void main() {
    vec2 p = vec2(float(gl_VertexIndex & 1), float(gl_VertexIndex >> 1));
    vec2 ndc = pc.rect.xy + p * pc.rect.zw;
    gl_Position = vec4(ndc.x, -ndc.y, 0.0, 1.0);
    uv = p;
}
