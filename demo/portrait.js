// A harbour seal drawn on the model's 48 × 48 grid. No photo or random seed.
export function portrait(smile = 0, light = 0) {
  const pixels = new Float32Array(48 * 48)
  const s = smile / 100
  for (let i = 0; i < pixels.length; i++) {
    const x = i % 48 - 23.5, y = Math.floor(i / 48) - 24
    const a = Math.abs(x), eye = a - 8.5
    const head = (a / 19.8) ** 2 + ((y - 1.4) / 19) ** 2
    let c = 28
    if (head < 1 || (y >= 4 && a < 20 && y < 19)) {
      c = 187
      if (head > .82 && (y < 2 || a > 18)) c = 146
      if (y < -5 && head > .69 && head < .88 && a > 6 && a < 15) c = 216
      if (y < -10 && y >= -13 && a > 6 && a <= 10) c = 216
      // Cheeks and catchlights.
      if (((a - 11.5) / 4) ** 2 + ((y - 3) / 2) ** 2 <= 1) c = 128
      if ((eye / 2.35) ** 2 + ((y + 2.5) / 3.2) ** 2 <= 1) {
        const glint = x < 0 ? eye : -eye
        c = glint >= 0 && glint < 2 && y >= -5 && y <= -4 ? 255 : 18
      }
      // Muzzle, nose, smile and whiskers. Blend the lip between adjacent rows.
      if ((a / 8.7) ** 2 + ((y - 6) / 6.5) ** 2 <= 1) c = 232
      if (y >= 1 && y <= 3 && a < 3.5 - (y - 1) * .85) c = 37
      const u = a / (6 + s * 1.5)
      const curve = 7 + s * (1.8 - 6 * u * u)
      if (u <= 1) c -= Math.round((c - 30) * Math.min(1, Math.max(0, 1.65 - Math.abs(y - curve))))
      if (a >= 12 && a < 21 && (y === 7 || y === 10 + Math.floor((a - 12) / 4))) c = 75
    }
    if (y > 15 + Math.round(1.3 * Math.cos(x * .53))) c = y < 19 ? 100 : 65
    // A soft shadow sweeping across one side. The smile geometry stays fixed.
    const shade = 1 - Math.abs(light) * .0085 / (1 + Math.exp((Math.sign(light) * x - 4) / 2.8))
    pixels[i] = Math.round(c * shade)
  }
  return pixels
}
