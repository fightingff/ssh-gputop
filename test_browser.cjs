// Run with Node and Playwright. No SSH, account access or external network.
const { chromium } = require("playwright"),
  { pathToFileURL } = require("url"),
  path = require("path"),
  assert = require("node:assert/strict");
const { spawn } = require("child_process");
(async () => {
  const browser = await chromium.launch();
  let proc;
  try {
    const page = await browser.newPage({ reducedMotion: "reduce" });
    const errors = [];
    page.on("pageerror", (e) => {
      console.error(e);
      errors.push(e.message);
    });
    page.setDefaultTimeout(7000);
    await page.route("**/*", (r) =>
      /^file:|^http:\/\/127\.0\.0\.1:/.test(r.request().url()) ? r.continue() : r.abort(),
    );
    const shot = async (name) => {
      if (!process.env.GPUTOP_SCREENSHOTS) return;
      await page.mouse.move(2, 2);
      await page.waitForTimeout(300);
      await page.screenshot({
        path: path.join(process.env.GPUTOP_SCREENSHOTS, name + ".png"),
        fullPage: true,
      });
    };
    const load = async (url) => {
      await page.goto(url);
      await page.locator("#panel h2").waitFor();
      await page.waitForFunction(
        () => document.getElementById("city").width > 300 || document.body.scrollWidth <= 360,
      );
    };
    await load(pathToFileURL(path.resolve(__dirname, "docs/index.html")).href);
    for (const [width, height] of [
      [1440, 900],
      [1280, 800],
      [930, 760],
      [390, 844],
      [320, 568],
    ]) {
      await page.setViewportSize({ width, height });
      await shot("gpu" + width);
      assert.equal(await page.evaluate(() => document.body.scrollWidth), width);
    }
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.locator("[data-metric=memory]").click();
    await page.locator("[data-tab=users]").click();
    await shot("user");
    await page.locator(".entry.user").first().click();
    await page.locator("#panel .entry").first().click();
    await page.locator("[data-tab=list]").click();
    assert.equal(await page.locator("#panel .entry").count(), 9);
    await shot("list");
    await page.locator("#replay").click();
    await page.locator("#frame").fill("15");
    assert.equal(await page.locator(".cursor").count(), 9);
    await shot("history");
    await page.locator("#run-tape").click();
    await page.waitForFunction(() => document.getElementById("frame").value === "16");
    await page.keyboard.press("Escape");
    await page.locator("#only-idle").click();
    assert.equal(await page.locator("#panel .entry").count(), 2);
    await shot("idle");
    await page.locator("#reset").click();
    await page.locator(".host").first().click();
    assert.equal(await page.locator("#panel h2").textContent(), "RTX 4090");
    await page.locator("#pause").click();
    await page.locator("#pause").click();
    proc = spawn("python3", ["-B", path.join(__dirname, "gputop.py"), "--demo", "--studio", "-w", "1"]);
    proc.stderr.on("data", (d) => console.error(d.toString()));
    const url = await new Promise((resolve, reject) => {
      proc.once("error", reject);
      proc.stdout.once("data", (d) => resolve(d.toString().trim()));
      proc.once("exit", () => reject(Error("failed to start")));
    });
    await load(url);
    await page.waitForFunction(() => document.getElementById("available").textContent.startsWith("3"));
    await shot("local");
    assert.equal(await page.locator("#project").isHidden(), true);
    assert.equal(await page.locator("#connection").textContent(), "匿名演示");
    await page.locator("[data-tab=list]").click();
    assert.equal(await page.locator("#panel .entry").count(), 9);
    proc.kill("SIGINT");
    await page.waitForFunction(() => document.querySelector("#connection").textContent === "连接中断");
    assert.equal(await page.locator("#panel .entry").count(), 0);
    console.log("Viewport, host, user, heatmap, idle, loopback and disconnect passed");
    assert.deepEqual(errors, []);
  } finally {
    proc?.kill("SIGINT");
    await browser.close();
  }
})();
