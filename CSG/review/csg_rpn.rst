I am trying to convert analytic CSG intersection from using CBT (complete
binary tree) to using RPN(reverse polish notation).  My only CBT impl uses the
nodeIdx to distinguish between left and right side leaf intersects.  How to do
the equivalent with RPN ? Could use the leftspan and rightspan - but those are
only on operation nodes not the prim nodes ?







I am using Kensler CSG - which means that sometimes you must repeat an
intersect of left or right subtree again with tmin advanced.  This is
presumably the cause of the need to keep track of left and right.  Any
suggestions for how to do that in RPN ?

               else   //   CTRL_LOOP_A/CTRL_LOOP_B
                {
                    int loopside  = ctrl == CTRL_LOOP_A ? left : right ;
                    int otherside = ctrl == CTRL_LOOP_A ? right : left ;

                    unsigned leftspan = nd->leftspan();
                    unsigned rightspan = nd->rightspan();

                    float tminAdvanced = fabsf(csg.data[loopside].w) + propagate_epsilon ;
                    float4 other = csg.data[otherside] ;  // need tmp as pop about to invalidate indices

                    ierr = csg_pop0(csg);                   if(ierr) break ;
                    ierr = csg_pop0(csg);                   if(ierr) break ;
                    ierr = csg_push(csg, other, otherIdx ); if(ierr) break ;

                    // looping is effectively backtracking, pop both and put otherside back
                    // SOURCE OF LEFT/RIGHT CONFUSION ?

                    bool loopLeft = ctrl == CTRL_LOOP_A ;
                    int loopStart = loopLeft ? nodeIdx - rightspan - leftspan : nodeIdx - rightspan  ;
                    int loopEnd   = loopLeft ? nodeIdx - rightspan + 1        : nodeIdx              ;

                    ierr = span_push( tr, nodeIdx,   endIdx,  tmin );         if(ierr) break ;
                    ierr = span_push( tr, loopStart, loopEnd, tminAdvanced ); if(ierr) break ;

                    act = BREAK  ;

                }                      // "return" or "recursive call"




That snippet clarifies everything. In Kensler's CSG algorithm, you are not
merely distinguishing left vs. right at initial evaluation—you are
re-evaluating a subtree with an advanced tmin while keeping the other child's
result on the stack, which reverses the order in which the two operands are
produced.

In an RPN (postfix) layout ending at an operator OP at nodeIdx:

[ left subtree: leftspan nodes ]  [ right subtree: rightspan nodes ]  [ OP at nodeIdx ]



Before the loop branch runs, the two operands sit on csg in standard RPN order:

* Lower slot (lhs slot): result from the left subtree.
* Top slot (rhs slot): result from the right subtree.



When you pop both and push other back:

* If CTRL_LOOP_A (re-intersecting LHS, other = RHS): You push RHS onto the
stack first. Later, when the re-evaluated LHS finishes, it pushes LHS on top of
RHS. Now the stack has [ ..., RHS, LHS ]—inverted relative to normal RPN order
([ LHS, RHS ]).

* If CTRL_LOOP_B (re-intersecting RHS, other = LHS): You push LHS onto the
stack first. Later, when the re-evaluated RHS finishes, it pushes RHS on top of
LHS. The stack has [ ..., LHS, RHS ]—normal RPN order.

Because CTRL_LOOP_A leaves [RHS, LHS] instead of [LHS, RHS], treating "top of
stack = RHS" and "second from top = LHS" unconditionally will swap them on an
A-loop unless you either normalize them at the operator or tag which operand is
LHS vs. RHS.



2. Two Clean Ways to Handle This in RPN


Option A: Tag Each Stack Slot with Side (is_rhs or Sign Bit), Not nodeIdx


Instead of relying on nodeIdx % 2 or fixed stack positions, store a side flag
per stack entry (or use the sign of .w / a small side bit in your CSG_Stack
payload):

* Normal left-subtree evaluation pushes with side = LEFT (-1).

* Normal right-subtree evaluation pushes with side = RIGHT (+1).

* When CTRL_LOOP_A re-runs the left subtree, that re-evaluation pushes its new
  result with side = LEFT, while other keeps side = RIGHT.

* When OP runs, pop the top two items s1 (top) and s2 (below top), and assign
  lhs and rhs by their side tag rather than assuming s1 is always rhs::

    // Pop top two results regardless of loop history
    // Assign lhs and rhs using each entry's recorded side tag (LEFT vs RIGHT)
    if (s1_is_right) {
        rhs = s1;
        lhs = s2;
    } else {
        lhs = s1;
        rhs = s2;
    }


This completely eliminates nodeIdx % 2 and makes CTRL_LOOP_A vs. CTRL_LOOP_B order-independent.




Option B: Keep Stack Order Consistent by Re-Evaluating Only When Needed

Notice why [RHS, LHS] happened in Option A's trace: you pushed other (RHS)
before LHS was recomputed. If your operator always reads top = RHS and second =
LHS, then whenever a CTRL_LOOP_A finishes and leaves [RHS, LHS], either:

* A small SWAP / side-aware pop at OP resolves lhs and rhs cleanly
  (recommended—zero extra passes), or

* You track a per-frame/per-node swapped flag indicating that the top two stack
  entries for this operator are [RHS, LHS].








#ifdef DEBUG
                printf("// %3d : stack peeking : left %d right %d (stackIdx)  %15s  l:%5s %10.4f    r:%5s %10.4f     leftIsCloser %d -> %s \n",
                           nodeIdx,left,right,
                           CSG::Name(typecode),
                           IntersectionState::Name(l_state), t_left,
                           IntersectionState::Name(r_state), t_right,
                           leftIsCloser,
                           CTRL::Name(ctrl)  );
#endif






                if( topside == SIDE_UNDEF && underside == SIDE_UNDEF )
                {
                    left = underIdx ;
                    right = topIdx ;
                }
                else if( topside == SIDE_UNDEF && underside > SIDE_UNDEF )
                {
                    left  = underside == SIDE_LEFT ? underIdx : topIdx     ;
                    right = underside == SIDE_LEFT ? topIdx   : underIdx ;
                }
                else if( topside > SIDE_UNDEF && underside == SIDE_UNDEF )
                {
                    left  = topside == SIDE_LEFT ? topIdx    : underIdx  ;
                    right = topside == SIDE_LEFT ? underIdx  : topIdx      ;
                }
                else if( topside > SIDE_UNDEF && underside > SIDE_UNDEF && topside != underside )
                {
                    left  = topside == SIDE_RIGHT ? underIdx : topIdx   ;
                    right = topside == SIDE_RIGHT ? topIdx   : underIdx ;
                }






