#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="Wallpaper4x"
VERSION="1.0.0"
APP_BUNDLE="$ROOT_DIR/$APP_NAME.app"
DIST_DIR="$ROOT_DIR/dist"
PKG_PATH="$DIST_DIR/${APP_NAME}-${VERSION}-arm64.pkg"
DMG_PATH="$DIST_DIR/${APP_NAME}-${VERSION}-arm64.dmg"

cd "$ROOT_DIR"

# 1. Build fresh Release .app bundle
chmod +x "$ROOT_DIR/Scripts/build_app.sh"
"$ROOT_DIR/Scripts/build_app.sh"

# 2. Ad-hoc sign bundle for clean local macOS execution
echo "🔏 Signing $APP_BUNDLE (ad-hoc)..."
codesign --force --deep --sign - "$APP_BUNDLE"

mkdir -p "$DIST_DIR"

# 3. Build native macOS .pkg installer
echo "📦 Creating macOS .pkg installer..."
rm -f "$PKG_PATH"
pkgbuild \
  --component "$APP_BUNDLE" \
  --install-location "/Applications" \
  --identifier "com.diegoguzman.Wallpaper4x.pkg" \
  --version "$VERSION" \
  "$PKG_PATH"

# 4. Build .dmg image with Applications drag-install link
echo "💿 Creating .dmg disk image..."
DMG_STAGE="$(mktemp -d)"
cp -R "$APP_BUNDLE" "$DMG_STAGE/"
ln -s /Applications "$DMG_STAGE/Applications"
rm -f "$DMG_PATH"
hdiutil create \
  -volname "$APP_NAME $VERSION" \
  -srcfolder "$DMG_STAGE" \
  -ov -format UDZO \
  "$DMG_PATH" >/dev/null
rm -rf "$DMG_STAGE"

echo "✅ Installer artifacts created:"
echo "   PKG: $PKG_PATH"
echo "   DMG: $DMG_PATH"
