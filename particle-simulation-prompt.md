# Particle Simulation Project Prompt

## Objective
Create a high-performance particle simulation using WebGPU (WGSL shaders) with HTML, CSS, and JavaScript. The goal is to render as many particles as possible (target: 10,000) moving smoothly in a browser environment.

## Technical Requirements

**Technology Stack:**
- WebGPU API for GPU-accelerated rendering
- WGSL (WebGPU Shading Language) for compute and vertex/fragment shaders
- Vanilla JavaScript (no frameworks)
- HTML5 Canvas element
- Dark, minimal CSS styling

## Visual Specifications

**Particle Appearance:**
- Simple, single-pixel particles (1x1 pixel each)
- Visible against dark background
- No visual effects, gradients, or fancy rendering
- Minimal aesthetic - just pixels moving on screen

**Visual Style:**
- Dark theme background
- Clean, minimal interface
- Particles should be clearly visible (bright color on dark background)

## Behavior Requirements

**Particle Movement:**
- All particles move in a single, consistent direction (left to right)
- Uniform velocity for all particles
- Particles should wrap around screen edges (continuous movement)
- No physics simulation needed (no gravity, collisions, or complex interactions)

**Performance:**
- Use GPU compute shaders for particle position updates
- Efficient memory usage and buffer management

## Non-Requirements

- No mouse/cursor interaction
- No click handlers or user input
- No complex visual effects (blur, trails, etc.)
- No particle-to-particle interactions
- No physics engine
- No external libraries or frameworks

## Implementation Notes

The implementation should leverage WebGPU's compute shaders to update particle positions on the GPU, then use a vertex/fragment shader pipeline to render the particles efficiently. This approach allows for handling thousands of particles while maintaining smooth performance.

## Deliverables

1. `index.html` - Main HTML file with canvas element
2. `style.css` - Dark, minimal styling
3. `main.js` - JavaScript initialization and WebGPU setup
4. `particle-compute.wgsl` - Compute shader for updating particle positions
5. `particle-render.wgsl` - Vertex and fragment shaders for rendering particles
6. `README.md` - Setup and run instructions

## Success Criteria

- Successfully renders 10,000+ particles
- Particles move smoothly in a single direction
- Clean, minimal dark-themed UI
- No visual glitches or performance issues

