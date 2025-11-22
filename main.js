// WebGPU Particle Simulation
// Renders 10,000+ particles moving left to right using GPU compute shaders

let PARTICLE_COUNT = 10000;
const PARTICLE_VELOCITY = 100.0; // pixels per second
const MIN_PARTICLES = 100;
const MAX_PARTICLES = 10000000;

let device;
let canvas;
let context;
let computePipeline;
let renderPipeline;
let particleBuffer;
let computeUniformBuffer;
let renderUniformBuffer;
let bindGroup;
let renderBindGroup;

// Particle structure: position (vec2) + velocity (vec2) = 16 bytes
const PARTICLE_SIZE = 16;

async function initWebGPU() {
    // Check if running on HTTPS or localhost (required for WebGPU)
    const isSecureContext = window.isSecureContext || location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1';
    if (!isSecureContext) {
        throw new Error('WebGPU requires HTTPS or localhost. Please use a local server or deploy to GitHub Pages.');
    }
    
    // Check for WebGPU support
    if (!navigator.gpu) {
        throw new Error('WebGPU is not supported in this browser. Use Chrome 113+, Edge 113+, or Opera 99+.');
    }

    // Request adapter and device
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) {
        throw new Error('Failed to get WebGPU adapter');
    }

    // Check adapter limits and request higher storage buffer binding size
    const adapterLimits = adapter.limits;
    const requestedLimits = {
        maxStorageBufferBindingSize: Math.min(
            adapterLimits.maxStorageBufferBindingSize,
            2147483644 // ~2GB, maximum typically supported
        ),
    };

    device = await adapter.requestDevice({
        requiredLimits: requestedLimits,
    });
    
    // Get canvas and context
    canvas = document.getElementById('particleCanvas');
    context = canvas.getContext('webgpu');
    
    if (!context) {
        throw new Error('Failed to get WebGPU context');
    }

    // Configure canvas
    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    context.configure({
        device: device,
        format: canvasFormat,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    // Set canvas size
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);
}

function resizeCanvas() {
    const devicePixelRatio = window.devicePixelRatio || 1;
    
    // Set canvas internal resolution to match device pixels
    canvas.width = window.innerWidth * devicePixelRatio;
    canvas.height = window.innerHeight * devicePixelRatio;
    
    // Set canvas CSS size to match logical pixels
    canvas.style.width = window.innerWidth + 'px';
    canvas.style.height = window.innerHeight + 'px';
    
    // Update uniform buffers if they exist
    if (renderUniformBuffer) {
        updateRenderUniforms();
    }
}

function createComputePipeline() {
    const computeShaderCode = `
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
    // Calculate particle index from 2D global thread ID
    // For 2D dispatch: globalId.x ranges 0 to (workgroupsX * 64 - 1)
    // globalId.y ranges 0 to (workgroupsY * 64 - 1), but represents the Y workgroup dimension
    // Linear index = globalId.x + globalId.y * (65535 * 64)
    let maxWorkgroupsX = 65535u;
    let workgroupSize = 64u;
    let threadsPerRow = maxWorkgroupsX * workgroupSize; // 4,194,240
    let index = globalId.x + globalId.y * threadsPerRow;
    if (index >= arrayLength(&particles)) {
        return;
    }

    // Update position: move left to right
    particles[index].position.x = particles[index].position.x + uniforms.particleVelocity * uniforms.deltaTime;
    
    // Wrap around screen edges
    if (particles[index].position.x > uniforms.canvasWidth) {
        particles[index].position.x = particles[index].position.x - uniforms.canvasWidth;
    }
    if (particles[index].position.x < 0.0) {
        particles[index].position.x = particles[index].position.x + uniforms.canvasWidth;
    }
    
    // Keep Y position constant (or wrap vertically if needed)
    if (particles[index].position.y > uniforms.canvasHeight) {
        particles[index].position.y = particles[index].position.y - uniforms.canvasHeight;
    }
    if (particles[index].position.y < 0.0) {
        particles[index].position.y = particles[index].position.y + uniforms.canvasHeight;
    }
}
`;
    const computeShaderModule = device.createShaderModule({
        label: 'Compute Shader',
        code: computeShaderCode,
    });

    computePipeline = device.createComputePipeline({
        label: 'Compute Pipeline',
        layout: 'auto',
        compute: {
            module: computeShaderModule,
            entryPoint: 'main',
        },
    });
}

function createRenderPipeline() {
    const renderShaderCode = `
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
`;
    const renderShaderModule = device.createShaderModule({
        label: 'Render Shader',
        code: renderShaderCode,
    });

    const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    
    renderPipeline = device.createRenderPipeline({
        label: 'Render Pipeline',
        layout: 'auto',
        vertex: {
            module: renderShaderModule,
            entryPoint: 'vs_main',
        },
        fragment: {
            module: renderShaderModule,
            entryPoint: 'fs_main',
            targets: [{
                format: canvasFormat,
            }],
        },
        primitive: {
            topology: 'triangle-list',
        },
    });
}

function createParticleBuffer(count = PARTICLE_COUNT) {
    const bufferSize = count * PARTICLE_SIZE;
    
    // Create buffer with initial particle data
    const particleData = new Float32Array(count * 4); // 4 floats per particle (x, y, vx, vy)
    
    // Initialize particles with random positions and zero velocity (velocity set in uniform)
    for (let i = 0; i < count; i++) {
        const index = i * 4;
        particleData[index] = Math.random() * canvas.width;     // x
        particleData[index + 1] = Math.random() * canvas.height; // y
        particleData[index + 2] = 0.0; // vx (not used, velocity is uniform)
        particleData[index + 3] = 0.0; // vy (not used)
    }
    
    // Destroy old buffer if it exists
    if (particleBuffer) {
        particleBuffer.destroy();
    }
    
    // Create GPU buffer
    particleBuffer = device.createBuffer({
        label: 'Particle Buffer',
        size: bufferSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    
    // Upload initial data
    device.queue.writeBuffer(particleBuffer, 0, particleData);
    
    // Recreate bind groups with new buffer (only if uniform buffers exist)
    if (computeUniformBuffer && renderUniformBuffer) {
        createBindGroups();
    }
}

function updateParticleCount(newCount) {
    PARTICLE_COUNT = newCount;
    createParticleBuffer(PARTICLE_COUNT);
    
    // Update display
    const display = document.getElementById('particleCountDisplay');
    if (display) {
        display.textContent = PARTICLE_COUNT.toLocaleString();
    }
}

function formatParticleCount(count) {
    return count.toLocaleString();
}

function createUniformBuffers() {
    // Compute uniform buffer
    computeUniformBuffer = device.createBuffer({
        label: 'Compute Uniform Buffer',
        size: 16, // 4 floats: deltaTime, canvasWidth, canvasHeight, particleVelocity
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    // Render uniform buffer
    renderUniformBuffer = device.createBuffer({
        label: 'Render Uniform Buffer',
        size: 8, // 2 floats: canvasWidth, canvasHeight
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    updateRenderUniforms();
}

function updateRenderUniforms() {
    const uniformData = new Float32Array([canvas.width, canvas.height]);
    device.queue.writeBuffer(renderUniformBuffer, 0, uniformData);
}

function updateComputeUniforms(deltaTime) {
    const uniformData = new Float32Array([
        deltaTime,
        canvas.width,
        canvas.height,
        PARTICLE_VELOCITY,
    ]);
    device.queue.writeBuffer(computeUniformBuffer, 0, uniformData);
}

function createBindGroups() {
    // Compute bind group
    bindGroup = device.createBindGroup({
        label: 'Compute Bind Group',
        layout: computePipeline.getBindGroupLayout(0),
        entries: [
            {
                binding: 0,
                resource: {
                    buffer: particleBuffer,
                },
            },
            {
                binding: 1,
                resource: {
                    buffer: computeUniformBuffer,
                },
            },
        ],
    });

    // Render bind group
    renderBindGroup = device.createBindGroup({
        label: 'Render Bind Group',
        layout: renderPipeline.getBindGroupLayout(0),
        entries: [
            {
                binding: 0,
                resource: {
                    buffer: particleBuffer,
                },
            },
            {
                binding: 1,
                resource: {
                    buffer: renderUniformBuffer,
                },
            },
        ],
    });
}

let lastTime = performance.now();
let fpsUpdateTime = performance.now();
let frameCount = 0;
let currentFPS = 0;

function updateStats() {
    const now = performance.now();
    frameCount++;
    
    // Update FPS every second
    if (now - fpsUpdateTime >= 1000) {
        currentFPS = Math.round(frameCount * 1000 / (now - fpsUpdateTime));
        frameCount = 0;
        fpsUpdateTime = now;
        
        const fpsDisplay = document.getElementById('fpsDisplay');
        if (fpsDisplay) {
            fpsDisplay.textContent = currentFPS;
        }
        
        // Update memory usage if available
        const memoryDisplay = document.getElementById('memoryDisplay');
        if (memoryDisplay) {
            if (performance.memory) {
                const usedMB = (performance.memory.usedJSHeapSize / 1048576).toFixed(1);
                const totalMB = (performance.memory.totalJSHeapSize / 1048576).toFixed(1);
                memoryDisplay.textContent = `${usedMB} / ${totalMB} MB`;
            } else if (navigator.deviceMemory) {
                memoryDisplay.textContent = `${navigator.deviceMemory} GB`;
            } else {
                memoryDisplay.textContent = 'N/A';
            }
        }
    }
}

function render() {
    const currentTime = performance.now();
    const deltaTime = (currentTime - lastTime) / 1000.0; // Convert to seconds
    lastTime = currentTime;
    
    // Update stats
    updateStats();

    // Update compute uniforms
    updateComputeUniforms(deltaTime);

    // Compute pass: update particle positions
    const computeEncoder = device.createCommandEncoder({ label: 'Compute Encoder' });
    const computePass = computeEncoder.beginComputePass();
    computePass.setPipeline(computePipeline);
    computePass.setBindGroup(0, bindGroup);
    
    const MAX_WORKGROUPS_PER_DIMENSION = 65535;
    const WORKGROUP_SIZE = 64;
    const totalWorkgroups = Math.ceil(PARTICLE_COUNT / WORKGROUP_SIZE);
    
    // Use 2D dispatch if we exceed the maximum workgroups per dimension
    if (totalWorkgroups <= MAX_WORKGROUPS_PER_DIMENSION) {
        // Single dimension dispatch
        computePass.dispatchWorkgroups(totalWorkgroups);
    } else {
        // 2D dispatch: X dimension uses max, Y dimension handles overflow
        const workgroupsX = MAX_WORKGROUPS_PER_DIMENSION;
        const workgroupsY = Math.ceil(totalWorkgroups / MAX_WORKGROUPS_PER_DIMENSION);
        computePass.dispatchWorkgroups(workgroupsX, workgroupsY);
    }
    computePass.end();

    // Render pass: draw particles
    const renderEncoder = device.createCommandEncoder({ label: 'Render Encoder' });
    const renderPass = renderEncoder.beginRenderPass({
        colorAttachments: [{
            view: context.getCurrentTexture().createView(),
            loadOp: 'clear',
            clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 },
            storeOp: 'store',
        }],
    });

    renderPass.setPipeline(renderPipeline);
    renderPass.setBindGroup(0, renderBindGroup);
    // Draw 6 vertices (quad) for each particle instance
    renderPass.draw(6, PARTICLE_COUNT);
    renderPass.end();

    // Submit both passes
    device.queue.submit([
        computeEncoder.finish(),
        renderEncoder.finish(),
    ]);

    requestAnimationFrame(render);
}

function setupSlider() {
    const slider = document.getElementById('particleSlider');
    const display = document.getElementById('particleCountDisplay');
    
    if (!slider || !display) return;
    
    // Update display initially
    display.textContent = formatParticleCount(PARTICLE_COUNT);
    
    // Add input event listener for real-time updates
    slider.addEventListener('input', (e) => {
        const newCount = parseInt(e.target.value);
        display.textContent = formatParticleCount(newCount);
    });
    
    // Add change event listener to update particles when slider is released
    slider.addEventListener('change', (e) => {
        const newCount = parseInt(e.target.value);
        updateParticleCount(newCount);
    });
}

async function init() {
    try {
        await initWebGPU();
        createComputePipeline();
        createRenderPipeline();
        createParticleBuffer();
        createUniformBuffers();
        createBindGroups();
        
        // Setup slider UI
        setupSlider();
        
        // Start animation loop
        render();
        
        console.log(`Initialized WebGPU particle simulation with ${PARTICLE_COUNT} particles`);
    } catch (error) {
        console.error('Failed to initialize WebGPU:', error);
        const isFileProtocol = location.protocol === 'file:';
        const errorMessage = isFileProtocol 
            ? 'Cannot load from file:// protocol. Use a local server or deploy to GitHub Pages.'
            : error.message;
        
        document.body.innerHTML = `
            <div style="color: #ff4444; padding: 20px; text-align: center; font-family: system-ui, sans-serif;">
                <h2>WebGPU Initialization Failed</h2>
                <p style="margin: 10px 0;">${errorMessage}</p>
                ${isFileProtocol ? `
                    <div style="margin-top: 20px; padding: 15px; background: #222; border-radius: 5px; text-align: left; max-width: 600px; margin-left: auto; margin-right: auto;">
                        <p style="margin: 5px 0; color: #aaa;"><strong>To test locally:</strong></p>
                        <p style="margin: 5px 0; color: #aaa;">1. Install a local server: <code style="background: #333; padding: 2px 6px; border-radius: 3px;">npm install -g http-server</code></p>
                        <p style="margin: 5px 0; color: #aaa;">2. Run: <code style="background: #333; padding: 2px 6px; border-radius: 3px;">http-server</code></p>
                        <p style="margin: 5px 0; color: #aaa;">3. Open: <code style="background: #333; padding: 2px 6px; border-radius: 3px;">http://localhost:8080</code></p>
                    </div>
                ` : ''}
                <p style="margin-top: 15px; font-size: 14px; color: #888;">
                    Make sure you're using a browser that supports WebGPU (Chrome 113+, Edge 113+, or Opera 99+)<br>
                    and accessing via HTTPS or localhost.
                </p>
            </div>
        `;
    }
}

// Start initialization when DOM is ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}

