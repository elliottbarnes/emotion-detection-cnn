// A procedural test card. Coordinates are measured in input pixels.
// No example photos, personal data or random seed are involved.
export function portrait(smile = 0, light = 0) {
  const pixels = new Float32Array(48 * 48)
  const s = smile / 100
  for (let i = 0; i < pixels.length; i++) {
    const x = i % 48 - 23.5, y = Math.floor(i / 48) - 23
    const a = Math.abs(x), d = a - 8
    const spot = (dx, dy, rx, ry) => Math.exp(-((dx / rx) ** 2 + (dy / ry) ** 2))
    const r = Math.hypot(x / (19.8 - Math.max(0, y - 4) * .26), (y + 1) / 23.5)
    let c = 38 + 25 * Math.cos((x - y) / 8)
    if (y > 15 && a < 9 + .25 * (y - 15)) c = 55 + (y - 15) * 7
    if (r < 1) {
      c = 187 - 98 * r ** 4 + 25 * spot(x + 3, y + 11, 11, 6)
      // Fringe, brows, orbits and catchlights.
      if (y < -17 - x * .13 + .018 * x * x + Math.sin(x / 3)) c = 43 + 14 * Math.cos(x + y / 3)
      c -= 92 * spot(d, y + 8.5 - .092 * d * d, 5.1, 1.1)
      c -= 83 * spot(d, y + 4, 6, 3.5)
      const eyelid = y + 3.8 - .048 * d * d
      c += 94 * spot(d, eyelid, 4, 1.6 - .4 * s)
      c -= 152 * spot(d, eyelid, 1.75, 1.75) + 50 * spot(d, eyelid + 1.5, 4.5, .6)
      c += 100 * spot(d + .65, eyelid + .55, .65, .55)
      // Nose, cheekbones and mouth.
      c -= 49 * spot(a - 2.3, y - 1, 1.4, 5) + 100 * spot(a - 2, y - 5.5, 1.2, .92)
      c += 49 * spot(x, y - 3.6, 1.7, 2) + (25 + 18 * s) * spot(d - 2, y - 3 + s, 4.2, 3.5)
      const u = a / (8 + s * 2)
      const lip = y - 11.8 + s * 4 * u ** 2
      const width = Math.max(0, 1 - u ** 2)
      if (u < 1.2) {
        c -= 63 * spot(u, lip, 1.15, 1 + 2.65 * width * Math.max(0, s))
        c -= 85 * spot(u, lip - Math.max(0, s) * width, 1, .77 + Math.max(s, 0) * width)
        if (s > 0 && u < 1) c += 125 * spot(u, lip + s * 1.2 * width, 1, 1.65 * width * s + .04)
      }
      c -= 35 * spot(a - 8 - 2 * s, y - 12 + 4 * s, 1.2, 1.2)
      c += light * .9 * x / 18
    }
    pixels[i] = Math.max(0, Math.min(255, Math.round(c)))
  }
  return pixels
}
