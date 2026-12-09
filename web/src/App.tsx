import { useEffect, useState } from "react"
import { Dices, Download, Moon, Sun } from "lucide-react"

import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Slider } from "@/components/ui/slider"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { type Info, png, useGenerator } from "@/lib/api"

const EXAMPLES = ["lol", "crying cat", "skull cowboy", "pizza on fire", "ghost in love", "sleepy moon", "angry avocado"]
const STYLE_LABELS: Record<string, string> = {
  any: "Any", openmoji: "OpenMoji", twemoji: "Twemoji", noto: "Noto",
  "noto 3d": "Noto 3D", "fluent flat": "Fluent", "fluent 3d": "Fluent 3D",
}
const MORPH_FRAMES = 8

export default function App() {
  const [info, setInfo] = useState<Info | null>(null)
  const [mode, setMode] = useState<"create" | "morph">("create")
  const [prompt, setPrompt] = useState("")
  const [morphTo, setMorphTo] = useState("")
  const [style, setStyle] = useState("any")
  const [guidance, setGuidance] = useState(5)
  const [steps, setSteps] = useState(40)
  const [seed, setSeed] = useState(7)
  const [view, setView] = useState<"noisy" | "guess">("noisy")
  const [dark, setDark] = useState(false)
  const [frame, setFrame] = useState(0)
  const { run, generate } = useGenerator()

  useEffect(() => {
    fetch("/api/info").then((r) => r.json()).then(setInfo).catch(() => setInfo(null))
  }, [])
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark)
  }, [dark])

  // Morph result plays as a ping-pong loop: A -> B -> A.
  const morphDone = mode === "morph" && run.final.length > 1
  useEffect(() => {
    if (!morphDone) return
    let i = 0
    const id = setInterval(() => {
      i = (i + 1) % (2 * MORPH_FRAMES - 2)
      setFrame(i < MORPH_FRAMES ? i : 2 * MORPH_FRAMES - 2 - i)
    }, 140)
    return () => clearInterval(id)
  }, [morphDone])

  const go = (p: string = prompt) => {
    if (run.running) return
    if (mode === "morph") {
      generate({ prompt: p, morph_to: morphTo, style, steps, guidance, seed, n: MORPH_FRAMES })
    } else {
      generate({ prompt: p, style, steps, guidance, seed, n: 4 })
    }
  }

  const live = view === "noisy" ? run.noisy : run.guess
  const shown = run.final.length ? run.final : live
  const progress = run.steps ? run.step / run.steps : 0
  const filmPicks = pickEvenly(run.film, 8)

  return (
    <div className="flex min-h-svh flex-col">
      <header className="flex items-center justify-between border-b px-8 py-4">
        <div className="flex items-baseline gap-4">
          <h1 className="text-3xl font-bold tracking-tight">MojiDiff</h1>
          <p className="text-lg text-muted-foreground">words → emoji, starting from pure noise</p>
        </div>
        <div className="flex items-center gap-5 font-mono text-sm text-muted-foreground">
          <span>{info ? `${info.params_m}M parameters · ${info.device}` : "model not connected"}</span>
          <span className="flex items-center gap-2">
            <span className="size-2.5 rounded-full bg-emerald-600" aria-hidden /> runs fully offline
          </span>
          <Button variant="ghost" size="icon" onClick={() => setDark(!dark)} aria-label="Toggle dark mode">
            {dark ? <Sun /> : <Moon />}
          </Button>
        </div>
      </header>

      <main className="grid flex-1 grid-cols-[minmax(340px,420px)_1fr] gap-12 px-8 py-6">
        <aside className="flex flex-col gap-5">
          <ToggleGroup type="single" variant="outline" value={mode} onValueChange={(v) => v && setMode(v as typeof mode)}
            className="w-full">
            <ToggleGroupItem value="create" className="flex-1 text-base data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">Create</ToggleGroupItem>
            <ToggleGroupItem value="morph" className="flex-1 text-base data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">Morph</ToggleGroupItem>
          </ToggleGroup>

          <div className="flex flex-col gap-3">
            <label htmlFor="prompt" className="text-sm font-medium">
              {mode === "morph" ? "Start from" : "Describe an emoji"}
            </label>
            <Input id="prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && go()} placeholder="a crying cat"
              className="h-14 text-xl md:text-xl" autoFocus />
            {!prompt && mode === "create" && <p className="text-xs text-muted-foreground">Leave it empty for a surprise.</p>}
            {mode === "morph" && (
              <>
                <label htmlFor="morph-to" className="text-sm font-medium">…and morph into</label>
                <Input id="morph-to" value={morphTo} onChange={(e) => setMorphTo(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && go()} placeholder="an angry face"
                  className="h-14 text-xl md:text-xl" />
              </>
            )}
            {mode === "create" && (
              <div className="flex flex-wrap gap-2">
                {EXAMPLES.map((ex) => (
                  <button key={ex} onClick={() => { setPrompt(ex); go(ex) }}
                    className="rounded-full border px-3 py-1 text-sm text-muted-foreground transition-colors hover:border-foreground hover:text-foreground">
                    {ex}
                  </button>
                ))}
              </div>
            )}
          </div>

          <Button onClick={() => go()} disabled={run.running} className="h-13 text-lg">
            {run.running ? `Denoising… ${run.step}/${run.steps}` : "Generate"}
          </Button>
          {run.error && <p role="alert" className="text-sm text-destructive">{run.error}</p>}

          <div className="flex flex-col gap-3">
            <span className="text-sm font-medium">Style</span>
            <ToggleGroup type="single" variant="outline" spacing={2} value={style}
              onValueChange={(v) => v && setStyle(v)} className="flex flex-wrap justify-start">
              {(info?.styles ?? Object.keys(STYLE_LABELS)).map((s) => (
                <ToggleGroupItem key={s} value={s} className="px-3 data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">{STYLE_LABELS[s] ?? s}</ToggleGroupItem>
              ))}
            </ToggleGroup>
          </div>

          <Setting label="Guidance" value={guidance.toFixed(1)}
            hint="How strictly to follow your words. 0 ignores them; very high gets harsh.">
            <Slider min={0} max={12} step={0.5} value={[guidance]} onValueChange={([v]) => setGuidance(v)} aria-label="Guidance" />
          </Setting>

          <div className="grid grid-cols-2 gap-6">
            <Setting label="Steps" value={String(steps)} hint="More = cleaner, slower.">
              <Slider min={5} max={100} step={5} value={[steps]} onValueChange={([v]) => setSteps(v)} aria-label="Steps" />
            </Setting>
            <Setting label="Seed" hint="Same seed = same emoji.">
              <div className="flex gap-2">
                <Input type="number" min={0} value={seed} aria-label="Seed" className="h-8 min-w-0 font-mono"
                  onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} />
                <Button variant="outline" size="icon-sm" aria-label="Random seed"
                  onClick={() => setSeed(Math.floor(Math.random() * 100000))}>
                  <Dices />
                </Button>
              </div>
            </Setting>
          </div>
        </aside>

        <section className="mx-auto flex w-full max-w-[min(100%,calc(100svh-330px))] min-w-0 flex-col gap-4">
          <div className="flex items-center gap-5">
            <span className="w-36 shrink-0 font-mono text-lg tabular-nums">
              {run.steps ? `step ${String(run.step).padStart(2, "0")} / ${run.steps}` : "ready"}
            </span>
            <span className="flex-1" />
            <ToggleGroup type="single" variant="outline" size="sm" value={view}
              onValueChange={(v) => v && setView(v as typeof view)}>
              <ToggleGroupItem value="noisy" className="data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">Noisy image</ToggleGroupItem>
              <ToggleGroupItem value="guess" className="data-[state=on]:bg-primary data-[state=on]:text-primary-foreground">Model's guess</ToggleGroupItem>
            </ToggleGroup>
            <span className="w-12 shrink-0 text-right font-mono text-sm text-muted-foreground">
              {run.seconds != null ? `${run.seconds}s` : ""}
            </span>
          </div>
          <div className="-mt-2 h-1.5 overflow-hidden rounded-full bg-muted" role="progressbar"
            aria-valuemin={0} aria-valuemax={run.steps} aria-valuenow={run.step}>
            <div className="h-full bg-highlight transition-[width] duration-150" style={{ width: `${progress * 100}%` }} />
          </div>

          {mode === "create" ? (
            <div className="grid w-full grid-cols-2 gap-4">
              {[0, 1, 2, 3].map((i) => (
                <Tile key={i} src={shown[i]} label={`seed ${seed + i}`} empty={!shown.length}
                  download={run.final[i] ? `mojidiff_${slug(prompt)}_seed${seed + i}.png` : undefined} />
              ))}
            </div>
          ) : (
            <div className="w-full">
              <Tile src={morphDone ? run.final[frame] : shown[0]} empty={!shown.length}
                label={morphDone ? `${prompt || "nothing"} → ${morphTo || "nothing"}` : "frame 1"} />
            </div>
          )}

          <Strip
            title={mode === "morph" && morphDone ? "Morph frames" : "From noise to emoji"}
            frames={mode === "morph" && morphDone ? run.final : filmPicks}
            caption={mode === "morph" && morphDone
              ? "Same starting noise for every frame; only the words slide from one prompt to the other."
              : "Each step, the model predicts which part of the image is noise and removes a little of it."}
          />
        </section>
      </main>

      <footer className="border-t px-8 py-3 text-xs text-muted-foreground">
        Denoiser trained from scratch on OpenMoji (CC BY-SA 4.0), Twemoji (CC BY 4.0), Noto Emoji (Apache 2.0) and Fluent Emoji (MIT). Text encoder: CLIP. Image decoder: SDXL VAE.
      </footer>
    </div>
  )
}

function Setting({ label, value, hint, children }: { label: string; value?: string; hint: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-baseline justify-between">
        <span className="text-sm font-medium">{label}</span>
        {value && <span className="font-mono text-sm tabular-nums">{value}</span>}
      </div>
      {children}
      <p className="text-xs text-muted-foreground">{hint}</p>
    </div>
  )
}

function Tile({ src, label, empty, download }: { src?: string; label: string; empty: boolean; download?: string }) {
  return (
    <figure className="group relative aspect-square overflow-hidden rounded-xl border bg-card">
      {src ? (
        <img src={png(src)} alt={label} className="size-full object-contain" />
      ) : (
        <div aria-hidden className="size-full opacity-25 [image-rendering:pixelated]"
          style={{ backgroundImage: empty ? `url(${NOISE})` : undefined, backgroundSize: "cover" }} />
      )}
      {src && (
        <figcaption className="absolute inset-x-0 bottom-0 flex items-center justify-between px-3 py-2 font-mono text-xs text-neutral-500 opacity-0 transition-opacity group-hover:opacity-100">
          {label}
          {download && (
            <a href={png(src)} download={download} aria-label={`Download ${label}`} className="rounded p-1 hover:bg-neutral-100">
              <Download className="size-4" />
            </a>
          )}
        </figcaption>
      )}
    </figure>
  )
}

function Strip({ title, frames, caption }: { title: string; frames: string[]; caption: string }) {
  if (!frames.length) return null
  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between gap-4">
        <span className="shrink-0 text-sm font-medium">{title}</span>
        <span className="truncate text-xs text-muted-foreground" title={caption}>{caption}</span>
      </div>
      <div className="grid grid-cols-8 gap-2">
        {frames.map((f, i) => (
          <img key={i} src={png(f)} alt={`frame ${i + 1}`} className="aspect-square w-full rounded-md border bg-card" />
        ))}
      </div>
    </div>
  )
}

/** n items spread evenly from first to last (always includes the last one). */
function pickEvenly<T>(items: T[], n: number): T[] {
  if (items.length <= n) return items
  return Array.from({ length: n }, (_, i) => items[Math.round((i * (items.length - 1)) / (n - 1))])
}

/** A tile of random colour static, made once in the browser: the starting point of every emoji. */
const NOISE = (() => {
  const c = document.createElement("canvas")
  c.width = c.height = 64
  const ctx = c.getContext("2d")!
  const img = ctx.createImageData(64, 64)
  for (let i = 0; i < img.data.length; i++) img.data[i] = i % 4 === 3 ? 255 : Math.random() * 255
  ctx.putImageData(img, 0, 0)
  return c.toDataURL()
})()

const slug = (s: string) => s.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").slice(0, 40) || "random"
