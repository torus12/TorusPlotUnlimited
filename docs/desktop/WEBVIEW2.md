# Microsoft Edge WebView2 and TorusPlot Studio

TorusPlot Studio draws its interface with the **Microsoft Edge WebView2 Runtime**, the
browser engine Windows provides to desktop apps. The statistics engine, figures and files
are all local Python; WebView2 only displays the interface (loaded from a file inside the
app, never from the internet).

## Who already has it

| Windows version | WebView2 Runtime |
|---|---|
| Windows 11 (all editions) | Included with Windows and kept up to date by Windows Update. Nothing to do. |
| Windows 10, version 1809 or later, with current updates | Usually present: Microsoft has been installing it through Microsoft Edge updates and Microsoft 365. |
| Windows 10 without it, Windows Server, locked-down PCs | Must be installed once (below). |
| Windows 10 before 1809, Windows 8.1 or older | Not supported by TorusPlot Studio (the installer refuses Windows older than 10.0.17763). |

The app and the installer detect the runtime from Microsoft's documented registry keys
(`HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}`,
the same key without `WOW6432Node`, and the per-user `HKCU` key; value `pv`).
`TorusPlot.exe --self-test report.json` reports the version it found.

## If it is missing

**Setup tells you before installing.** If the runtime is not found, the "Ready to install"
page shows a message pointing to Microsoft's download page. TorusPlot installs anyway; it
will start once the runtime is present.

Install it from Microsoft (free, one time, about 2 minutes):

1. Open <https://developer.microsoft.com/microsoft-edge/webview2/> in any browser.
2. Under **Evergreen Bootstrapper** (needs internet) or **Evergreen Standalone Installer**
   (offline, choose **x64**), download and run the installer.
3. Start TorusPlot Studio.

## Bundling the runtime installer in Setup (for IT / offline sites)

Microsoft permits shipping its Evergreen installers with an application (see
<https://learn.microsoft.com/microsoft-edge/webview2/concepts/distribution>). The installer
script supports this without code changes:

1. Download Microsoft's **Evergreen Bootstrapper** (`MicrosoftEdgeWebview2Setup.exe`, about
   2 MB, from the page above).
2. Save it as `desktop/installer/redist/MicrosoftEdgeWebview2Setup.exe`.
3. Run `python tools/build_desktop.py`.

Inno Setup then includes it (`#define BundleWebView2` is set automatically when the file
exists) and runs `MicrosoftEdgeWebview2Setup.exe /silent /install` during Setup, **only on
PCs that lack the runtime**. The bootstrapper downloads the runtime from Microsoft, so it
still needs internet on that PC; for fully offline sites use the Evergreen *Standalone*
installer instead (about 180 MB; rename it to the same file name, it accepts the same
`/silent /install` arguments).

**Status in this build:** the 0.2.0 installer does **not** include the bootstrapper. It was
not downloaded, because downloading third-party executables into the project needs the
owner's explicit approval. Everything else is in place; adding the file and rebuilding is
the only step.

## Why not ship a "fixed version" runtime inside the app?

A fixed-version WebView2 runtime adds over 250 MB, must be updated by us for every security
fix, and on Windows 10 needs extra folder permissions for unpackaged apps. The Evergreen
runtime is updated by Microsoft and shared with other apps. See DECISIONS.md D-045.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| TorusPlot Studio shows a message "The Microsoft Edge WebView2 runtime is needed" and closes | Runtime missing: install it as above. |
| Window opens but stays blank | Very old runtime or a policy blocking `file://` content in WebView2. Update the runtime; check Group Policy "Microsoft Edge WebView2" settings. |
| Corporate PC blocks the runtime | Ask IT to deploy the Evergreen Standalone Installer (x64) or allow it through the software center. |
