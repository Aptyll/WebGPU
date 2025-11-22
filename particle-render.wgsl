// Vertex and fragment shaders for rendering particles

struct Particle {
    position: vec2<f32>,
    velocity: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> particles: array<Particle>;
@group(0) @binding(1) var<uniform> uniforms: RenderUniforms;

struct RenderUniforms {
    canvasWidth: f32,
    canvasHeight: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) instanceIndex: u32) -> VertexOutput {
    let particle = particles[instanceIndex];
    
    // Convert particle position from pixel space to normalized device coordinates
    let x = (particle.position.x / uniforms.canvasWidth) * 2.0 - 1.0;
    let y = 1.0 - (particle.position.y / uniforms.canvasHeight) * 2.0;
    
    // Create a 1x1 pixel quad centered on the particle position
    let offsets = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, -0.5), // bottom-left
        vec2<f32>(0.5, -0.5),  // bottom-right
        vec2<f32>(-0.5, 0.5),  // top-left
        vec2<f32>(-0.5, 0.5),  // top-left
        vec2<f32>(0.5, -0.5),  // bottom-right
        vec2<f32>(0.5, 0.5)    // top-right
    );
    
    let offset = offsets[vertexIndex];
    let pixelSize = 1.0 / uniforms.canvasWidth; // Size of 1 pixel in NDC
    
    var output: VertexOutput;
    output.position = vec4<f32>(
        x + offset.x * pixelSize,
        y + offset.y * pixelSize,
        0.0,
        1.0
    );
    output.color = vec4<f32>(1.0, 1.0, 1.0, 1.0); // White particles
    
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    return input.color;
}

