A=target/release/examples/answers; case $1 in q05) R="room=900 whole=1200"; N=60;; *) R="room=640 whole=1050"; N=30;; esac
echo "=== LEASE $R"; $A /tmp/m lab/lease.json n=40 show=40 $R
echo "=== SQUAD 2 $R"; $A /tmp/m /tmp/en.json n=$N show=5 $R
echo "=== FRENCH $R"; $A /tmp/m /tmp/fr.json n=$N joined=10 show=5 $R
