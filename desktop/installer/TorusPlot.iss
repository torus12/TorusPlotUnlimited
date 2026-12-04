; Inno Setup script for TorusPlot Studio (Windows x64).
; Built by tools/build_desktop.py, which passes:
;   /DAppVersion=x.y.z  /DSourceDir=<PyInstaller one-folder output>  /DOutputDir=<dist folder>
; Optional: put Microsoft's WebView2 Evergreen bootstrapper at
;   desktop\installer\redist\MicrosoftEdgeWebview2Setup.exe
; to have Setup install the runtime on PCs that lack it (see docs/desktop/WEBVIEW2.md).

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "..\..\dist\desktop\TorusPlot"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist\desktop"
#endif
#define AppName "TorusPlot Studio"
#define AppExe "TorusPlot.exe"
#define Publisher "Torus Washington LLC"
#define WebView2Guid "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
#if FileExists(AddBackslash(SourcePath) + "redist\MicrosoftEdgeWebview2Setup.exe")
  #define BundleWebView2
#endif

[Setup]
AppId={{6C1F3D7A-6B0E-4E64-9C2B-3F6A1D2B9E71}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#Publisher}
AppCopyright=Copyright (c) 2026 {#Publisher}
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
VersionInfoDescription={#AppName} Setup
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
; Per-user install by default (no administrator rights needed); Setup offers an all-users install.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
WizardStyle=modern
WizardImageFile=..\assets\installer\wizard-large.bmp
WizardSmallImageFile=..\assets\installer\wizard-small.bmp
SetupIconFile=..\assets\TorusPlot.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
LicenseFile=..\..\LICENSE
OutputDir={#OutputDir}
OutputBaseFilename=TorusPlot-Setup-{#AppVersion}-x64
Compression=lzma2/max
SolidCompression=yes
ChangesAssociations=yes
CloseApplications=yes
RestartApplications=no
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "associate"; Description: "Open TorusPlot project files (.tplot) with {#AppName}"; GroupDescription: "File types:"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
Source: "..\..\THIRD_PARTY_NOTICES.md"; DestDir: "{app}"; Flags: ignoreversion
#ifdef BundleWebView2
Source: "redist\MicrosoftEdgeWebview2Setup.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall; Check: NeedsWebView2
#endif

[InstallDelete]
; A previous version's Python runtime folder is replaced as a whole on upgrade.
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Comment: "Statistics and publication figures"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.tplot"; ValueType: string; ValueName: ""; ValueData: "TorusPlot.Project"; Flags: uninsdeletevalue; Tasks: associate
Root: HKA; Subkey: "Software\Classes\.tplot\OpenWithProgids"; ValueType: string; ValueName: "TorusPlot.Project"; ValueData: ""; Flags: uninsdeletevalue; Tasks: associate
Root: HKA; Subkey: "Software\Classes\TorusPlot.Project"; ValueType: string; ValueName: ""; ValueData: "TorusPlot project"; Flags: uninsdeletekey; Tasks: associate
Root: HKA; Subkey: "Software\Classes\TorusPlot.Project\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#AppExe},0"; Tasks: associate
Root: HKA; Subkey: "Software\Classes\TorusPlot.Project\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: associate
Root: HKA; Subkey: "Software\Classes\Applications\{#AppExe}\SupportedTypes"; ValueType: string; ValueName: ".tplot"; ValueData: ""; Flags: uninsdeletekey

[Run]
#ifdef BundleWebView2
Filename: "{tmp}\MicrosoftEdgeWebview2Setup.exe"; Parameters: "/silent /install"; StatusMsg: "Installing the Microsoft Edge WebView2 runtime..."; Check: NeedsWebView2; Flags: waituntilterminated
#endif
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
function WebView2Version(): String;
var
  V: String;
begin
  Result := '';
  if RegQueryStringValue(HKLM, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{#WebView2Guid}', 'pv', V) and (V <> '') and (V <> '0.0.0.0') then
    Result := V
  else if RegQueryStringValue(HKLM, 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{#WebView2Guid}', 'pv', V) and (V <> '') and (V <> '0.0.0.0') then
    Result := V
  else if RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\{#WebView2Guid}', 'pv', V) and (V <> '') and (V <> '0.0.0.0') then
    Result := V;
end;

function NeedsWebView2(): Boolean;
begin
  Result := WebView2Version() = '';
end;

procedure CurPageChanged(CurPageID: Integer);
begin
#ifndef BundleWebView2
  if (CurPageID = wpReady) and NeedsWebView2() then
    MsgBox('TorusPlot Studio displays its interface with the Microsoft Edge WebView2 runtime, which was not found on this PC.' + #13#10#13#10 +
           'Windows 11 includes it. On Windows 10, install the "Evergreen" WebView2 runtime from Microsoft' + #13#10 +
           '(https://developer.microsoft.com/microsoft-edge/webview2/) before starting TorusPlot Studio.',
           mbInformation, MB_OK);
#endif
end;
