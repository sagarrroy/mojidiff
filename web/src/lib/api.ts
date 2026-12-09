import { useCallback, useRef, useState } from "react"

export type Info = { styles: string[]; device: string; params_m: number }

export type Request = {
  prompt: string
  style: string
  steps: number
  guidance: number
  seed: number
  n: number
  morph_to?: string
}

type Message =
  | { type: "step"; step: number; steps: number; noisy: string[]; guess: string[] }
  | { type: "done"; images: string[]; seconds: number; prompt: string }
  | { type: "error"; message: string }

export type Run = {
  running: boolean
  step: number
  steps: number
  noisy: string[]
  guess: string[]
  final: string[]
  film: string[] // noisy view of image 0 at every step, for the filmstrip
  seconds: number | null
  error: string | null
}

const empty: Run = { running: false, step: 0, steps: 0, noisy: [], guess: [], final: [], film: [], seconds: null, error: null }

export const png = (b64: string) => `data:image/png;base64,${b64}`

/** One WebSocket per generation; every denoising step arrives as a message. */
export function useGenerator() {
  const [run, setRun] = useState<Run>(empty)
  const socket = useRef<WebSocket | null>(null)

  const generate = useCallback((req: Request) => {
    socket.current?.close()
    setRun({ ...empty, running: true, steps: req.steps })
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/generate`)
    socket.current = ws
    ws.onopen = () => ws.send(JSON.stringify(req))
    ws.onmessage = (e) => {
      const msg: Message = JSON.parse(e.data)
      if (msg.type === "step") {
        setRun((r) => ({ ...r, step: msg.step, steps: msg.steps, noisy: msg.noisy, guess: msg.guess, film: [...r.film, msg.noisy[0]] }))
      } else if (msg.type === "done") {
        setRun((r) => ({ ...r, running: false, final: msg.images, seconds: msg.seconds }))
        ws.close()
      } else {
        setRun((r) => ({ ...r, running: false, error: msg.message }))
        ws.close()
      }
    }
    ws.onerror = () => setRun((r) => ({ ...r, running: false, error: "Can't reach the MojiDiff server. Is `uv run server.py` running?" }))
  }, [])

  return { run, generate }
}
