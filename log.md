### January 1, 2027, week 1, project 1

- Time spent: about 2 hours
- What I predicted: 0.01 is slow, 0.2 is faster than 0.1, 0.3 jumps around but settles, 1 never settles.
- What happened: 0.2 settled but flipped around 3. 0.3 and 1 grew without end. At exactly 0.25 the error flipped between -4 and 4 forever.
- What broke, and why: I printed the old guess next to the new weight, because I updated w before printing. I also committed without pushing.
- What I can explain now: why the sign of the error moves w up or down. Why a step that is too big runs away. The limit is 1 / x², so it depends on the input but not on the target.
- What I still don't understand: how to define weights in much bigger neural networks?
- Next step: explain training in five sentences, rebuild the loop from a blank file, then commit and push.