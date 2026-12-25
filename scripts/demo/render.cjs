// Render an asciicast (v2) to an MP4 video: replays it in xterm.js inside headless Chromium,
// captures frames at a fixed rate and pipes them to ffmpeg.
//
//   npm install @xterm/xterm@5 playwright      (once)
//   node scripts/demo/render.cjs demo.cast demo.mp4 [fps]
const fs = require("fs");
const { spawn } = require("child_process");
const { chromium } = require("playwright");

const [castPath, outPath, fpsArg] = process.argv.slice(2);
const FPS = Number(fpsArg || 15);
const lines = fs.readFileSync(castPath, "utf8").trim().split("\n");
const header = JSON.parse(lines[0]);
const events = lines.slice(1).map((l) => JSON.parse(l)).filter((e) => e[1] === "o");
const duration = (events.length ? events[events.length - 1][0] : 0) + 1.5;

const html = `<!DOCTYPE html><html><head><style>
  html,body{margin:0;background:#e9e6df;}
  .stage{padding:36px;display:inline-block;background:linear-gradient(135deg,#f3efe6,#e3ddd0);}
  .win{background:#111317;border-radius:14px;box-shadow:0 30px 60px -25px rgba(0,0,0,.55),0 0 0 1px #262a31;overflow:hidden}
  .bar{height:38px;display:flex;align-items:center;gap:8px;padding:0 16px;border-bottom:1px solid #262a31;position:relative}
  .bar i{width:12px;height:12px;border-radius:50%;display:block}
  .bar span{position:absolute;left:0;right:0;text-align:center;color:#8a919c;font:600 13px system-ui,sans-serif}
  #term{padding:14px 18px 18px}
  .xterm-viewport{overflow:hidden!important}
</style></head><body><div class="stage" id="stage"><div class="win">
  <div class="bar"><i style="background:#ff5f57"></i><i style="background:#febc2e"></i><i style="background:#28c840"></i><span>Terminal: tweeter</span></div>
  <div id="term"></div></div></div></body></html>`;

(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1400, height: 900 }, deviceScaleFactor: 2 });
  await page.setContent(html);
  await page.addStyleTag({ path: require.resolve("@xterm/xterm/css/xterm.css") });
  await page.addScriptTag({ path: require.resolve("@xterm/xterm/lib/xterm.js") });
  await page.evaluate(({ cols, rows }) => {
    window.term = new Terminal({
      cols, rows, fontSize: 15, lineHeight: 1.2, cursorBlink: false, allowProposedApi: true,
      fontFamily: '"JetBrains Mono", "DejaVu Sans Mono", "Noto Color Emoji", monospace',
      theme: { background: "#111317", foreground: "#d7dae0", cursor: "#d7dae0", magenta: "#c792ea", brightMagenta: "#c792ea",
               green: "#5fd38d", brightGreen: "#5fd38d", cyan: "#6cc4ff", brightCyan: "#6cc4ff", black: "#3b4048", brightBlack: "#7c838e" },
    });
    term.open(document.getElementById("term"));
    window.feed = (data) => new Promise((resolve) => term.write(data, resolve));
  }, { cols: header.width, rows: header.height });
  await page.evaluate(() => document.fonts.ready);
  const stage = await page.$("#stage");

  const ff = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(FPS), "-i", "-",
    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p", "-r", "30", "-c:v", "libx264", "-preset", "medium",
    "-crf", "20", "-movflags", "+faststart", outPath], { stdio: ["pipe", "inherit", "inherit"] });

  let i = 0, frame = null;
  const total = Math.ceil(duration * FPS);
  for (let n = 0; n < total; n++) {
    const t = n / FPS;
    let chunk = "";
    while (i < events.length && events[i][0] <= t) chunk += events[i++][2];
    if (chunk || !frame) {
      await page.evaluate((d) => feed(d), chunk);
      frame = await stage.screenshot({ type: "png" });
    }
    if (!ff.stdin.write(frame)) await new Promise((r) => ff.stdin.once("drain", r));
    if (n % (FPS * 10) === 0) process.stderr.write(`frame ${n}/${total}\n`);
  }
  ff.stdin.end();
  await new Promise((r) => ff.on("close", r));
  await browser.close();
  console.log(`Wrote ${outPath} (${duration.toFixed(1)}s)`);
})();
