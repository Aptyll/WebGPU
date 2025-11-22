// Compute shader for updating particle positions
// Each particle moves left to right with uniform velocity

struct Particle {
    position: vec2<f32>,
    velocity: vec2<f32>,
}

@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<uniform> uniforms: Uniforms;

struct Uniforms {
    deltaTime: f32,
    canvasWidth: f32,
    canvasHeight: f32,
    particleVelocity: f32,
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
    let index = globalId.x;
    if (index >= arrayLength(&particles)) {
        return;
    }

    var particle = &particles[index];
    
    // Update position: move left to right
    particle.position.x = particle.position.x + uniforms.particleVelocity * uniforms.deltaTime;
    
    // Wrap around screen edges
    if (particle.position.x > uniforms.canvasWidth) {
        particle.position.x = particle.position.x - uniforms.canvasWidth;
    }
    if (particle.position.x < 0.0) {
        particle.position.x = particle.position.x + uniforms.canvasWidth;
    }
    
    // Keep Y position constant (or wrap vertically if needed)
    if (particle.position.y > uniforms.canvasHeight) {
        particle.position.y = particle.position.y - uniforms.canvasHeight;
    }
    if (particle.position.y < 0.0) {
        particle.position.y = particle.position.y + uniforms.canvasHeight;
    }
}

