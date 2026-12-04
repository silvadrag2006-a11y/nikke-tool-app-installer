; Inno Setup 6 Script for Universal Game Automation Studio
#define MyAppName "Game Auto Studio"
#define MyAppVersion "1.0.0"
#define MyAppPublisher "silvadrag2006-a11y"
#define MyAppURL "https://github.com/silvadrag2006-a11y/nikke-tool-app-installer"
#define MyAppExeName "GameAutoStudio.exe"

[Setup]
AppId={{8E4A2C1D-7F3B-4B9A-9D1E-3F7A6C2B8E10}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}
AppUpdatesURL={#MyAppURL}
DefaultDirName={autopf}\Game Auto Studio
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist\installer
OutputBaseFilename=Game-Auto-Studio-Setup-{#MyAppVersion}
SetupIconFile=..\assets\app_icon.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
AppMutex=GameAutoStudioMutex
CloseApplications=yes
RestartApplications=yes
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\GameAutoStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\ROI Calibrator"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--tool roi_calibrator"
Name: "{group}\Asset Cropper"; Filename: "{app}\{#MyAppExeName}"; Parameters: "--tool asset_cropper"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent
