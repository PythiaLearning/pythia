A=target/release/examples/answers; case $1 in q05) R="room=900 whole=1200"; W=1200;; *) R="room=640 whole=1050"; W=3000;; esac
case $2 in
lease) echo "=== LEASE $R"; $A /tmp/m lab/lease.json n=40 show=40 $R
echo "=== FOLLOW whole=$W"; $A /tmp/m lab/follow.json n=24 talk=2 room=640 whole=$W show=99
echo "=== TALK whole=$W"; $A /tmp/m lab/lease.json n=24 talk=6 room=640 whole=$W show=99;;
squad) echo "=== SQUAD 2 $R"; $A /tmp/m /tmp/en.json n=60 show=5 $R;;
french) echo "=== FRENCH $R"; $A /tmp/m /tmp/fr.json n=60 joined=10 show=5 $R;;
esac
