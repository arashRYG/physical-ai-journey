### January 1, 2027, week 1, project 1

- Time spent: about 2 hours
- What I predicted: 0.01 is slow, 0.2 is faster than 0.1, 0.3 jumps around but settles, 1 never settles.
- What happened: 0.2 settled but flipped around 3. 0.3 and 1 grew without end. At exactly 0.25 the error flipped between -4 and 4 forever.
- What broke, and why: I printed the old guess next to the new weight, because I updated w before printing. I also committed without pushing.
- What I can explain now: why the sign of the error moves w up or down. Why a step that is too big runs away. The limit is 1 / x², so it depends on the input but not on the target.
- What I still don't understand: how to define weights in much bigger neural networks?
- Next step: explain training in five sentences, rebuild the loop from a blank file, then commit and push.


### January 1, 2027, week 1, project 2

- Time spent: 2 hours
- What I predicted: 0.01 falls later but also reaches about 0.25. 0.5 bounces and never stabilizes.
- What happened: 0.01 ended near 0.23. 0.5 grew until the loss overflowed.
- What broke, and why: I didn't reset the sums each round. I saved the loss before averaging it, then once per point instead of once per round.
- What I can explain now: why we average over the points, why the loss stops above 0 with noisy data, and how to spot a learning rate that is too high.
- What I still don't understand: i still dont get why we have the factor 2 in the equation for w. why not some other equation?
- Next step: project 3, tiny backpropagation engine.

### January 2, 2027, week 1, project 3

- Time spent: 3,4 hours
- Task: changed the rule. Instead of writing the engine, I did a new chain by hand and found a bug in backward().
- What happened: correct in the end, with hints for the gradients of h and w1. ChatGPT wrote the engine.
- What broke, and why: I first missed that h reaches the guess in two ways. I also wrote + instead of * in backward().
- What I can explain now: at each link, multiply the incoming gradient by the multiplier. If a value is used more than once, add the results.
- Still open: I haven't written backward() myself.
- Next step: project 4, tic-tac-toe network.