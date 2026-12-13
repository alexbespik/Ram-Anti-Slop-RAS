#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cargo build --locked --release
# Never sign or archive leftovers (or follow links) in a previous bundle.
stage=$(mktemp -d target/release/.ras.XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
app=$stage/RAS.app
contents=$app/Contents
mkdir -p "$contents/MacOS" "$contents/Resources"
cp target/release/ras "$contents/MacOS/ras"
cp LICENSE "$contents/Resources/"
cat > "$contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.alexbespik.ras</string>
<key>CFBundleName</key><string>RAS</string>
<key>CFBundleExecutable</key><string>ras</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>LSUIElement</key><true/>
</dict></plist>
PLIST
cargo metadata --locked --offline --filter-platform aarch64-apple-darwin --format-version 1 |
  /usr/bin/python3 -I -c '
import json, pathlib, sys
for pkg in json.load(sys.stdin)["packages"]:
    if not pkg["source"]: continue
    root = pathlib.Path(pkg["manifest_path"]).parent
    print(root.name, pkg["license"])
    if pkg["name"] in ("objc2", "objc2-encode"):
        print(pathlib.Path("LICENSE-objc2").read_text())
    else:
        primary = root / "LICENSE-MIT"
        print((primary if primary.exists() else root / "LICENSE").read_text())
    if (root / "LICENSE-UNICODE").exists(): print((root / "LICENSE-UNICODE").read_text())
' > "$contents/Resources/ThirdPartyNotices.txt"
/usr/bin/codesign --force --sign - "$app"
/usr/bin/codesign --verify --strict "$app"
/usr/bin/ditto -c -k --keepParent --norsrc --noextattr "$app" "$stage/RAS.zip"
if [[ -e target/release/RAS.app || -L target/release/RAS.app ]]; then
    mv target/release/RAS.app "$stage/previous.app"
fi
mv "$app" target/release/RAS.app
mv -fh "$stage/RAS.zip" target/release/RAS.zip
