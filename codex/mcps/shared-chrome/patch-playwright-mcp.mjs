#!/usr/bin/env node
// Patch @playwright/mcp so that, with PLAYWRIGHT_MCP_OWN_TABS=1, each MCP session attached to
// the shared Chrome (--cdp-endpoint) only drives tabs it opened itself:
//   1. existing pages and pages opened by other sessions are not adopted;
//      only popups opened from its own tabs are;
//   2. newTab() registers the page it created explicitly;
//   3. dispose() closes its own tabs so they do not pile up in the shared Chrome.
// Without the env var the behavior is unchanged. Re-run after upgrading @playwright/mcp.
import fs from "node:fs";
import path from "node:path";

const MARKER = "/* chrome-review:own-tabs */";
const mcpDir = process.argv[2] || "/home/tiger/local/node-24.21.0/lib/node_modules/@playwright/mcp";
const file = path.join(mcpDir, "node_modules/playwright-core/lib/coreBundle.js");

let src = fs.readFileSync(file, "utf8");
if (src.includes(MARKER)) {
  console.log(`already patched: ${file}`);
  process.exit(0);
}

const patches = [
  {
    name: "adopt only own pages",
    from: `        for (const page of browserContext.pages())
          this._onPageCreated(page);
        this._disposables.push(eventsHelper.addEventListener(browserContext, "page", (page) => this._onPageCreated(page)));
        return browserContext;`,
    to: `        ${MARKER}
        if (process.env.PLAYWRIGHT_MCP_OWN_TABS !== "1") {
          for (const page of browserContext.pages())
            this._onPageCreated(page);
          this._disposables.push(eventsHelper.addEventListener(browserContext, "page", (page) => this._onPageCreated(page)));
        } else {
          this._disposables.push(eventsHelper.addEventListener(browserContext, "page", (page) => {
            page.opener().then((opener) => {
              if (opener && this._tabs.some((t) => t.page === opener) && !this._tabs.some((t) => t.page === page))
                this._onPageCreated(page);
            }).catch(() => {
            });
          }));
        }
        return browserContext;`,
  },
  {
    name: "register page from newTab",
    from: `        const page = await browserContext.newPage();
        this._setCurrentTab(this._tabs.find((t) => t.page === page));`,
    to: `        const page = await browserContext.newPage();
        if (!this._tabs.some((t) => t.page === page))
          this._onPageCreated(page);
        this._setCurrentTab(this._tabs.find((t) => t.page === page));`,
  },
  {
    name: "close own tabs on dispose",
    from: `        for (const tab2 of this._tabs)
          await tab2.dispose();
        this._tabs.length = 0;`,
    to: `        for (const tab2 of [...this._tabs]) {
          await tab2.dispose();
          if (process.env.PLAYWRIGHT_MCP_OWN_TABS === "1")
            await tab2.page.close().catch(() => {
            });
        }
        this._tabs.length = 0;`,
  },
];

for (const p of patches) {
  const n = src.split(p.from).length - 1;
  if (n !== 1) {
    console.error(`patch "${p.name}": expected 1 match, found ${n}; @playwright/mcp version changed?`);
    process.exit(1);
  }
  src = src.replace(p.from, () => p.to);
}

const backup = `${file}.orig`;
if (!fs.existsSync(backup)) fs.copyFileSync(file, backup);
fs.writeFileSync(file, src);
console.log(`patched: ${file} (backup: ${backup})`);
