A=target/release/examples/answers; case $2 in
gate) O="room=900";; nogate) O="room=900 gate=0";; small) O="room=450";;
talk) for x in "alone=1" "alone=0 again=2" "alone=0 again=0"; do for r in 900 3000; do echo "=== TALK $x whole=$r"; $A /tmp/m lab/lease.json n=24 talk=6 room=900 whole=$r $x show=99; $A /tmp/m lab/follow.json n=24 talk=2 room=900 whole=$r $x show=99; done; done; exit;;
esac
echo "=== LEASE $O"; $A /tmp/m lab/lease.json n=40 show=40 $O
echo "=== SQUAD 2 $O"; $A /tmp/m /tmp/en.json n=$3 show=5 $O
echo "=== FRENCH $O"; $A /tmp/m /tmp/fr.json n=$3 joined=10 show=5 $O
