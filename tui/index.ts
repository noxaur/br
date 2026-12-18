import { basename } from "node:path"
import { createCliRenderer, ImageRenderable, RGBA, TextAttributes, type OptimizedBuffer } from "@opentui/core"
import { preview, render, Resources, type Options } from "./render"

const opt: Options = JSON.parse(process.argv[2])
const [bg, ink, muted, line, accent, alert] =
  ["#131619", "#edf1f4", "#a2abb6", "#363b42", "#80dfcb", "#ff9f85"].map(RGBA.fromHex)
const bold = TextAttributes.BOLD
let phase = "Rendering"
let error = ""
let done = 0
let seconds = 0
let exposure = 0
let resources: Resources
let sampledAt = 0
let controller: AbortController | undefined
let pixels: Float32Array | undefined

function rate(value: number) {
  if (!Number.isFinite(value) || !value) return "–"
  const units = ["", "k", "M", "G", "T"]
  let i = 0
  while (value >= 1000 && i < units.length - 1) {
    value /= 1000
    i++
  }
  return value.toFixed(value < 10 ? 2 : value < 100 ? 1 : 0) + units[i]
}

function bytes(n: number) {
  if (!n) return "–"
  const units = ["B", "KiB", "MiB", "GiB", "TiB"]
  let i = 0
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024
    i++
  }
  return n.toFixed(i && n < 100 ? 1 : 0) + " " + units[i]
}

function elapsed(t: number) {
  if (t > 0 && t < 0.1) return Math.ceil(t * 1000) + " ms"
  if (t < 60) return t.toFixed(1) + " s"
  const minutes = Math.floor(t / 60)
  return `${minutes}m ${Math.floor(t % 60).toString().padStart(2, "0")}s`
}

function layout(w: number, h: number) {
  const split = w >= 74 && h >= 21
  const pad = split && w >= 100 ? 3 : 2
  const top = split && h >= 30 ? 2 : 1
  const side = split ? Math.min(42, Math.max(32, Math.round(w * 0.34))) : w
  const x = split ? side + pad + 1 : pad
  const y = split ? top : top + 3
  return { pad, top, split, side, x, y, width: w - x - pad, height: h - y - (split ? top : top + 2) }
}

const clean = (s: string) => s.replace(/[\x00-\x1f\x7f-\x9f]/g, " ")
const name = clean(basename(opt.scene))
const backend = { cpu: "CPU", metal: "GPU · Metal", cuda: "GPU · CUDA" }[opt.backend]
const resolution = `${opt.width} × ${opt.height}`

function draw(buffer: OptimizedBuffer) {
  const { width: w, height: h } = buffer
  const { pad, top, split, side, x, y, width, height } = layout(w, h)
  const inner = side - pad * 2
  const end = side - pad
  const pct = Math.floor(done * 100 / opt.spp) + "%"
  const status = phase === "Failed" ? alert : phase === "Cancelled" ? muted : accent
  if (w < 36 || h < 11) {
    buffer.drawTextFit(`${phase} ${pct}  ·  q quit`, 0, 0, w, status, bg, true)
    return
  }
  const label = (row: number, text: string, color = ink, max = inner) =>
    buffer.drawTextFit(text, pad, row, max, color, bg, true)
  const right = (row: number, text: string, color = ink) =>
    buffer.drawText(text, end - Bun.stringWidth(text), row, color, bg)
  const rule = (row: number) => label(row, "─".repeat(inner), line)
  const field = (row: number, key: string, value: string) => {
    label(row, key, muted, inner - Bun.stringWidth(value) - 1)
    right(row, value)
  }

  const footer = h - top - 1
  const action = controller ? "c cancel" : "r rerun"
  const hints = [action, inner >= 32 ? "+/− exposure" : "+/− EV", "q quit"]
  let at = pad
  for (const hint of hints) {
    if (hint === "q quit") at = end - hint.length
    const key = hint.split(" ")[0]
    buffer.drawText(key, at, footer, accent, bg, bold)
    buffer.drawText(hint.slice(key.length), at + key.length, footer, muted, bg)
    at += hint.length + Math.floor((inner - hints.join("").length) / 2)
  }

  const heading = (row: number, title: string, value: string) => {
    const space = inner - value.length - 2
    if (Bun.stringWidth(title) <= space) buffer.drawText(title, pad, row, ink, bg, bold)
    else label(row, title, ink, space)
    right(row, value, muted)
  }
  heading(top, name, split ? resolution : backend)
  const ev = `${exposure > 0 ? "+" : ""}${exposure.toFixed(1)} EV`
  const mode = { kitty: "Kitty", sixel: "Sixel", blocks: "Blocks" }[image.effectiveProtocol]
  if (!split) {
    label(top + 1, `${phase}  ${pct}`, status)
    right(top + 1, `${mode}  ${ev}`, muted)
  } else {
    for (let j = top; j <= footer; j++) buffer.drawText("│", side, j, line, bg)
    // Reserve 19 rows for content. Distribute spare rows between groups
    // first, then expand each group of four fields in steps of three.
    const spare = h - top * 2 - 19
    const gap = spare >= 7 ? 2 : 1
    const deviceGap = spare >= 10 ? 2 : 1
    const settingsGap = spare >= 13 ? 2 : 1
    const row = top + (spare >= 3 ? 2 : 1)
    buffer.drawText(`● ${phase}`, pad, row, status, bg, bold)
    right(row, pct, status)
    label(row + 1, "━".repeat(inner), line)
    label(row + 1, "━".repeat(Math.floor(inner * done / opt.spp)), status)

    // Keep the rate and estimate stable between completed ranges.
    const duration = controller ? sampledAt : seconds
    const eta = done && done < opt.spp ? elapsed(duration * (opt.spp - done) / done) : "–"
    const metrics = row + (spare >= 2 ? 3 : 2)
    field(metrics, "Samples", `${done} / ${opt.spp} spp`)
    field(metrics + gap, "Samples/s", rate(done * opt.width * opt.height / duration))
    field(metrics + gap * 2, "Elapsed", elapsed(seconds))
    if (phase === "Complete") field(metrics + gap * 3, "PFM size", bytes(resources.fileBytes))
    else if (controller) field(metrics + gap * 3, "ETA", eta)

    const output = footer - (spare >= 1 ? 2 : 1)
    const start = output - (spare >= 4 ? 2 : 1) - settingsGap * 3
    const last = metrics + gap * 3
    const space = start - last - deviceGap * 3
    const device = last + Math.floor(space / 2)
    rule(last + Math.floor((device - last) / 2))
    const model = clean(resources.model).replace(/\((?:R|TM)\)/gi, "").replace(/ @ .+$/, "")
      .replace(/^NVIDIA GeForce /, "GeForce ").replace(/\s+/g, " ")
    heading(device, model || (controller && !done ? "Device" : "Unknown device"), backend)
    const detail = device + deviceGap
    if (opt.backend === "cpu") field(detail, "Threads", resources.threads ? String(resources.threads) : "–")
    if (opt.backend === "metal") field(detail, "Metal allocated", bytes(resources.metalBytes))
    if (opt.backend === "cuda") field(detail, "VRAM total", bytes(resources.vram))
    field(detail + deviceGap, "Peak host RAM", bytes(resources.peakRSS))
    field(detail + deviceGap * 2, "Total CPU time", resources.cpuSeconds ? elapsed(resources.cpuSeconds) : "–")

    rule(start - Math.floor((start - device - deviceGap * 3) / 2))
    field(start, "Preview", mode)
    field(start + settingsGap, "Exposure", ev)
    field(start + settingsGap * 2, "Path depth", String(opt.depth))
    field(start + settingsGap * 3, "Seed", String(opt.seed))
    const prefix = phase === "Complete" ? "Saved" : "Output"
    const path = Bun.stringWidth(opt.output) + prefix.length + 2 > inner ? "…/" + basename(opt.output) : opt.output
    if (Bun.stringWidth(path) + prefix.length + 1 <= inner) field(output, prefix, clean(path))
    else label(output, `${prefix}  ${clean(path)}`, muted)
  }
  if (!pixels || error) {
    const msg = clean(error || (controller ? "Waiting for the first sample" : "Press r to render again"))
    const col = x + Math.max(0, Math.floor((width - Bun.stringWidth(msg)) / 2))
    buffer.drawTextFit(msg, col, y + Math.floor(height / 2), width, error ? alert : muted, bg, true)
  }
}

// Some terminals identify themselves before they answer OpenTUI's probes.
// In multiplexers, defer to the negotiated capabilities of the inner terminal.
function protocol() {
  const { TERM = "", TERM_PROGRAM = "", TMUX, STY } = process.env
  if (opt.image !== "auto" || TMUX || STY || /^(screen|tmux)/.test(TERM)) return opt.image
  if (/^(xterm-)?(kitty|ghostty)$/.test(TERM) || /^(kitty|ghostty|wezterm)$/i.test(TERM_PROGRAM)) return "kitty"
  if (TERM_PROGRAM === "iTerm.app") return "sixel"
  return "auto"
}

const ui = await createCliRenderer({
  backgroundColor: bg, useMouse: false, exitOnCtrlC: false, consoleMode: "disabled",
  onDestroy: () => controller?.abort(),
})
const image = new ImageRenderable(ui, { position: "absolute", fit: "fit", protocol: protocol() })
ui.root.add(image)
ui.addPostProcessFn(draw)
function resize() {
  const box = layout(ui.width, ui.height)
  image.visible = ui.width >= 36 && ui.height >= 11 && !error
  image.left = box.x
  image.top = box.y
  image.width = Math.max(1, box.width)
  image.height = Math.max(1, box.height)
}
ui.on("resize", resize)
resize()

function updatePreview() {
  if (!pixels) return
  const source = preview(pixels, opt, exposure)
  image.source = source
  source.dispose()
}

async function start() {
  if (controller) return
  controller = new AbortController()
  error = ""
  phase = "Rendering"
  done = seconds = 0
  resources = new Resources(opt.backend)
  sampledAt = 0
  pixels = undefined
  image.source = undefined
  resize()
  const begin = performance.now()
  const tick = () => {
    seconds = (performance.now() - begin) / 1000
    ui.requestRender()
  }
  const timer = setInterval(tick, 100)
  tick()
  try {
    await render(opt, controller.signal, resources, (count, frame) => {
      done = count
      pixels = frame
      updatePreview()
      tick()
      sampledAt = seconds
    })
    phase = "Complete"
  } catch (e) {
    const detail = e instanceof Error ? e.message : String(e)
    if (controller.signal.aborted || detail === "Cancelled") {
      phase = "Cancelled"
    } else {
      phase = "Failed"
      error = detail.split("\n").at(-1)!
      if (!ui.isDestroyed) resize()
    }
  } finally {
    clearInterval(timer)
    controller = undefined
    if (!ui.isDestroyed) tick()
  }
}

ui.keyInput.on("keypress", key => {
  if (key.name === "q" || (key.ctrl && key.name === "c")) {
    ui.destroy()
  } else if (key.name === "c" || key.name === "escape") {
    controller?.abort()
  } else if (key.name === "r") {
    void start()
  } else if (["+", "=", "-"].includes(key.sequence)) {
    exposure = Math.max(-12, Math.min(12, exposure + (key.sequence === "-" ? -0.5 : 0.5)))
    updatePreview()
    ui.requestRender()
  }
})

await start()
await ui.closed
if (error) {
  console.error(`br tui: ${error}`)
  process.exitCode = 1
}
