import { mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs"
import { cpus } from "node:os"
import { dirname, join } from "node:path"
import { NativeImage, type ImageRenderProtocol } from "@opentui/core"

export interface Options {
  scene: string
  output: string
  backend: "cpu" | "metal" | "cuda"
  image: ImageRenderProtocol
  width: number
  height: number
  spp: number
  depth: number
  seed: number
}

// Device identity comes from the renderer that actually ran each GPU range.
// The host's default graphics adapter may not be the device selected by CUDA.
export class Resources {
  model = ""
  threads = 0
  peakRSS = 0
  fileBytes = 0
  cpuSeconds = 0
  metalBytes = 0
  vram = 0

  constructor(backend: Options["backend"]) {
    if (backend === "cpu") this.model = cpus()[0]?.model.trim() ?? ""
  }

  record(log: string) {
    this.model = /^device=(.+?) (?:group|vram_bytes)=/m.exec(log)?.[1] ?? this.model
    this.threads = Number(/\bthreads (\d+)/.exec(log)?.[1] ?? 0)
    this.peakRSS = Math.max(this.peakRSS, Number(/\bpeak_rss=(\d+)/.exec(log)?.[1] ?? 0))
    this.cpuSeconds += Number(/\bcpu_seconds=([\d.]+)/.exec(log)?.[1] ?? 0)
    this.metalBytes = Math.max(this.metalBytes, Number(/\ballocated=(\d+)/.exec(log)?.[1] ?? 0))
    this.vram = Number(/\bvram_bytes=(\d+)/.exec(log)?.[1] ?? 0)
  }
}

// br emits little-endian, bottom-up RGB floats. Only the preview is display encoded.
export function preview(rgb: Float32Array, { width, height }: Options, stops: number) {
  const rgba = new Uint8Array(width * height * 4)
  const gain = 2 ** stops
  for (let y = 0; y < height; y++) {
    let i = (height - y - 1) * width * 3
    let j = y * width * 4
    for (let x = 0; x < width; x++) {
      for (let c = 0; c < 3; c++) {
        const value = Math.max(0, Math.min(1, gain * rgb[i++]))
        const encoded = value < 0.0031308 ? 12.92 * value : 1.055 * value ** (1 / 2.4) - 0.055
        rgba[j++] = Math.round(encoded * 255)
      }
      rgba[j++] = 255
    }
  }
  return NativeImage.fromRgba(rgba, width, height)
}

// Run through the public launcher so each range respects the interactive compute queue.
// Keep the full sequence length and seed unchanged, as in br run --split-sequence.
export async function render(opt: Options, signal: AbortSignal, resources: Resources,
                             update: (done: number, frame: Float32Array) => void) {
  const { width, height, spp, seed, depth, scene, output, backend } = opt
  const total = new Float64Array(width * height * 3)
  const frame = new Float32Array(total.length)
  const temp = mkdtempSync(join(dirname(output), ".br-tui-"))
  const part = join(temp, "part.pfm")
  const header = Buffer.from(`PF\n${width} ${height}\n-1.0\n`)
  try {
    let done = 0
    while (done < spp) {
      // Show a first image after one sample, then at most 31 more updates.
      const count = done === 0 ? 1 : Math.min(spp - done, Math.ceil((spp - 1) / 31))
      const child = Bun.spawn([join(import.meta.dir, "../br"), backend, "--sample-range",
        String(done), String(spp), scene, part, ...[width, height, count, depth, seed].map(String)],
        { stdin: "ignore", stdout: "ignore", stderr: "pipe", env: { ...process.env, BR_TUI_STATS: "1" } })
      const stop = () => child.kill("SIGTERM")
      signal.addEventListener("abort", stop, { once: true })
      const [code, log] = await Promise.all([child.exited, new Response(child.stderr).text()])
      signal.removeEventListener("abort", stop)
      signal.throwIfAborted()
      if (code !== 0) throw new Error(code === 130 ? "Cancelled" : log.trim() || `br exited with status ${code}`)
      resources.record(log)

      const data = readFileSync(part)
      if (!data.subarray(0, header.length).equals(header) || data.length !== header.length + frame.byteLength) {
        throw new Error("Renderer returned an invalid PFM frame")
      }
      resources.fileBytes = data.length
      const samples = new DataView(data.buffer, data.byteOffset + header.length)
      done += count
      for (let i = 0; i < frame.length; i++) {
        total[i] += count * samples.getFloat32(i * 4, true)
        frame[i] = total[i] / done
      }
      update(done, frame)
    }
    writeFileSync(part, Buffer.concat([header, Buffer.from(frame.buffer)]))
    renameSync(part, output)
  } finally {
    rmSync(temp, { recursive: true, force: true })
  }
}
