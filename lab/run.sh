A=target/release/examples/answers
for r in 450 900 3000; do for l in none q l p; do echo "=== LEAN $l whole=$r"; LEAN=$l $A /tmp/m lab/follow.json n=24 talk=2 room=$(( r > 900 ? 900 : r )) whole=$r show=99 | grep -E "^TALK|^  1"; done; done
