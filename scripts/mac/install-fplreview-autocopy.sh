#!/bin/bash
# Install (or remove) a background job on your Mac that copies each new FPL Review
# CSV export from ~/Downloads to Gegenbot's data/fplreview/ folder on the Pi.
#
#   bash install-fplreview-autocopy.sh user@pi-address [remote folder]
#   bash install-fplreview-autocopy.sh --uninstall
#
# The remote folder defaults to gegenbot/data/fplreview (relative to your home on the Pi).
# You are asked for the Pi's password once, to set up a key for password-free copying.
set -euo pipefail

LABEL="com.gegenbot.fplreview-copy"
HOME_DIR="$HOME/.gegenbot"
COPIER="$HOME_DIR/fplreview-copy.sh"
CONFIG="$HOME_DIR/fplreview-copy.conf"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
KEY="$HOME/.ssh/gegenbot_pi"

if [[ "${1:-}" == "--uninstall" ]]; then
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  rm -f "$PLIST" "$COPIER" "$CONFIG"
  echo "Removed. The SSH key $KEY was kept; delete it by hand if you no longer need it."
  exit 0
fi

if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 user@pi-address [remote folder]" >&2
  exit 1
fi
TARGET="$1"
REMOTE_DIR="${2:-gegenbot/data/fplreview}"

mkdir -p "$HOME_DIR" "$HOME/.ssh" "$HOME/Library/LaunchAgents"
chmod 700 "$HOME/.ssh"

# 1. A key for this job only, installed on the Pi (asks for the Pi password once).
if [[ ! -f "$KEY" ]]; then
  ssh-keygen -q -t ed25519 -N "" -C "gegenbot-fplreview-copy" -f "$KEY"
fi
if ! ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=10 "$TARGET" true 2>/dev/null; then
  echo "Enter the Pi's password to allow password-free copying:"
  ssh -o ConnectTimeout=10 "$TARGET" \
    'umask 077; mkdir -p ~/.ssh; cat >> ~/.ssh/authorized_keys' < "$KEY.pub"
fi
ssh -i "$KEY" -o BatchMode=yes "$TARGET" "mkdir -p '$REMOTE_DIR'"

printf 'TARGET=%q\nREMOTE_DIR=%q\nKEY=%q\n' "$TARGET" "$REMOTE_DIR" "$KEY" > "$CONFIG"

# 2. The copier: send each new FPL Review export once.
cat > "$COPIER" <<'COPIER'
#!/bin/bash
# Copies new FPL Review exports (fplreview*.csv with <gw>_Pts and <gw>_xMins columns,
# downloaded in the last 14 days) from ~/Downloads to the Pi. Each file is sent once.
set -uo pipefail
source "$HOME/.gegenbot/fplreview-copy.conf"
SENT="$HOME/.gegenbot/fplreview-sent.txt"
touch "$SENT"

notify() { osascript -e "display notification \"$1\" with title \"Gegenbot\"" 2>/dev/null || true; }

if ! ls "$HOME/Downloads" >/dev/null 2>&1; then
  echo "$(date) cannot read ~/Downloads: allow access in System Settings > Privacy & Security" >&2
  exit 1
fi

find "$HOME/Downloads" -maxdepth 1 -type f -iname 'fplreview*.csv' -mtime -14 -print0 |
while IFS= read -r -d '' file; do
  header=$(head -1 "$file")
  [[ "$header" == *_Pts* && "$header" == *_xMins* && "$header" == *ID* ]] || continue
  sum=$(shasum -a 256 "$file" | cut -d' ' -f1)
  grep -qx "$sum" "$SENT" && continue
  name="fplreview_$(date +%Y%m%d-%H%M%S).csv"
  # Copy under a temporary name, then rename, so the bot never reads half a file.
  if scp -q -i "$KEY" -o BatchMode=yes -o ConnectTimeout=15 "$file" "$TARGET:$REMOTE_DIR/.$name.part" &&
     ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=15 "$TARGET" "mv '$REMOTE_DIR/.$name.part' '$REMOTE_DIR/$name'"; then
    echo "$sum" >> "$SENT"
    echo "$(date) sent $(basename "$file") as $name"
    notify "FPL Review export sent to the Pi"
  else
    echo "$(date) could not reach $TARGET; will retry" >&2
  fi
done
COPIER
chmod +x "$COPIER"

# 3. Run it whenever Downloads changes, every 10 minutes as a backstop, and at login.
cat > "$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$COPIER</string></array>
  <key>WatchPaths</key><array><string>$HOME/Downloads</string></array>
  <key>StartInterval</key><integer>600</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$HOME_DIR/fplreview-copy.log</string>
  <key>StandardErrorPath</key><string>$HOME_DIR/fplreview-copy.log</string>
</dict>
</plist>
PLIST

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"

echo "Installed. New FPL Review CSVs in ~/Downloads are copied to $TARGET:$REMOTE_DIR"
echo "Log: $HOME_DIR/fplreview-copy.log"
echo "If macOS asks whether bash may access your Downloads folder, click Allow."
