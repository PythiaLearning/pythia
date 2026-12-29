A=target/release/examples/answers
echo "=== LEASE"; $A /tmp/m lab/lease.json lab/w.txt w=$2 room=900 n=40 show=40
echo "=== SQUAD 2"; $A /tmp/m /tmp/en.json lab/w.txt w=$2 room=900 n=$3 show=6
echo "=== FRENCH"; $A /tmp/m /tmp/fr.json lab/w.txt w=$2 room=900 n=$3 joined=10 show=6
