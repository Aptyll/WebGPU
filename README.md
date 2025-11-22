# WebGPU Particle Simulation

A high-performance particle simulation using WebGPU compute shaders to render 10,000+ particles moving smoothly across the screen.

## Features

- **GPU-Accelerated**: Uses WebGPU compute shaders for efficient particle position updates
- **High Performance**: Renders 10,000 particles at 60 FPS
- **Minimal Design**: Clean, dark-themed interface with single-pixel particles
- **Vanilla JavaScript**: No frameworks or external dependencies

## Requirements

- A modern browser with WebGPU support:
  - Chrome 113+ (or Chromium-based browsers)
  - Edge 113+
  - Opera 99+
  - Safari 18+ (with WebGPU enabled)

## Setup

**Important**: WebGPU and ES modules require HTTPS or localhost. You cannot open `index.html` directly via `file://` protocol.

### Local Development

1. Install a local HTTP server:
   ```bash
   npm install -g http-server
   ```

2. Run the server in the project directory:
   ```bash
   http-server
   ```

3. Open `http://localhost:8080` in your browser

### GitHub Pages Deployment

1. Push your code to a GitHub repository
2. Go to Settings → Pages
3. Select your branch and save
4. Your site will be available at `https://yourusername.github.io/repository-name`

The shaders are embedded in the JavaScript file, so no build step is required.

## Project Structure

```
.
├── index.html              # Main HTML file with canvas
├── style.css              # Dark, minimal styling
├── main.js                # WebGPU initialization, animation loop, and embedded shaders
├── particle-compute.wgsl  # Compute shader source (optional, embedded in main.js)
├── particle-render.wgsl   # Render shader source (optional, embedded in main.js)
└── README.md             # This file
```

**Note**: The shaders are embedded directly in `main.js`, so the `.wgsl` files are optional reference files. Always use a local server or deploy to GitHub Pages - do not open `index.html` directly via `file://`.

## How It Works

1. **Initialization**: WebGPU device and context are initialized
2. **Particle Buffer**: 10,000 particles are initialized with random positions
3. **Compute Shader**: Each frame, a compute shader updates all particle positions on the GPU
4. **Render Shader**: Particles are rendered as 1x1 pixel quads using a vertex/fragment shader pipeline
5. **Animation Loop**: The compute and render passes run continuously at 60 FPS

## Customization

- **Particle Count**: Change `PARTICLE_COUNT` in `main.js` (line 4)
- **Velocity**: Adjust `PARTICLE_VELOCITY` in `main.js` (line 5)
- **Particle Color**: Modify the color in `particle-render.wgsl` (line 50)

## Performance Notes

- The simulation uses GPU compute shaders for maximum performance
- Each particle is rendered as a minimal quad (6 vertices)
- Buffer updates are optimized to minimize CPU-GPU transfers
- The workgroup size of 64 is optimized for most GPUs

## Browser Compatibility

WebGPU is still relatively new. If you encounter issues:

1. Ensure you're using a supported browser version
2. Check that WebGPU is enabled (usually enabled by default in supported versions)
3. Verify you're accessing via `http://localhost` (not `file://`)
4. Check browser console for specific error messages

## License

This project is provided as-is for educational and demonstration purposes.

