A=target/release/examples/answers
echo "=== LEASE"; $A /tmp/m lab/lease.json lab/w.txt w=$2 room=900 n=40 show=40
echo "=== SQUAD 2"; $A /tmp/m /tmp/en.json lab/w.txt w=$2 room=900 n=60 show=6
[ -f /tmp/fr.json ] && { echo "=== FRENCH"; $A /tmp/m /tmp/fr.json lab/w.txt w=$2 room=900 n=40 joined=20 show=6; target/release/examples/recall /tmp/fr.json 1; target/release/examples/recall /tmp/fr.json 20; } || true
