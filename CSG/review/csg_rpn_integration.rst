review/csg_rpn_integration
===========================


CBT review
-----------

Current "__intersection__is" implicitly assumes CBT serialization order
with the root node first::

     997     HitGroupData* hg  = (HitGroupData*)optixGetSbtDataPointer();
     998     int nodeOffset = hg->prim.nodeOffset ;
     999     int globalPrimIdx = hg->prim.globalPrimIdx ;
    1000
    1001     const CSGNode* node = params.geom.node + nodeOffset ;  // root of tree
    1002     const float4* plan = params.geom.plan ;
    1003     const qat4*   itra = params.geom.itra ;
    ....
    1015     bool valid_isect = intersect_prim(isect, node, plan, itra, t_min , ray_origin, ray_direction, dumpxyz );


intersect_prim mostly passes thru to intersect_tree - which does CSGNode::subNum to give the number of nodes::

    276 TREE_FUNC
    277 void intersect_tree( bool& valid_isect, float4& isect, const CSGNode* node, const float4* plan0, const qat4* itra0, const float t_min , const float3& ray_origin, const float3& ray_direction, bool dumpxyz )
    278 {
    279     const int numNode=node->subNum() ;   // SO THIS SHOULD NO LONGER EVER BE 1
    280     unsigned height = TREE_HEIGHT(numNode) ; // 1->0, 3->1, 7->2, 15->3, 31->4
    281     float propagate_epsilon = 0.0001f ;  // ?
    282     int ierr = 0 ;
    283
    284     LUT lut ;
    285     Tranche tr ;
    286     tr.curr = -1 ;
    287
    288     unsigned fullTree = PACK4(0,0, 1 << height, 0 ) ;  // leftmost: 1<<height,  root:1>>1 = 0 ("parent" of root)
    289


CSGImport sets subNum::

    437     // IsCompound : > CSG_ZERO, < CSG_LEAF
    438     //
    439     // Q: Is this actually needed by anything ?
    440     // A: YES, for example its how intersect_tree gets numNode,
    441     //    without the subNum would get no intersects onto booleans
    442     //
    443     if(CSG::IsCompound(root->typecode()) && !CSG::IsList(root->typecode()))
    444     {
    445         assert( bn > 0 );
    446         root->setSubNum( bn );    // crucially this is the count of complete binary tree nodes - including zeros (but not any sub prim)
    447         root->setSubOffset( 0 );
    448     }
    449



RPN testing - have to jump thru hoops to provide root - the last node in the sequence
---------------------------------------------------------------------------------------

::

    167 inline void csg_intersect_rpn_test::intersect(int primIdx)
    168 {
    169     const sprim& pr = prim[primIdx];
    170
    171     int NUM = ssys::getenvint("NUM", 1'000'000 );
    172
    173     sbbox_rays bbr ;
    174     bbr.add_fibonacci_lattice( pr.bbox,  NUM );
    175
    176     srpn*    node0 = rpn->node.data();
    177     srpn*    root = node0 + pr.nodeOffset + pr.numNode - 1 ;
    178     // in RPN serialization root node is last, unlike CBT where root is first
    179     // HMM: s_RPN should collect sprim perhaps ?
    180
    181     float4*  plan0 = rpn->plan.data();
    182     qat4*    itra0 = rpn->itra.data();
    183     sparm*   parm0 = rpn->parm.data();
    184
    185     bool dumpxyz = false ;
    186
    187     for(size_t i=0 ; i < bbr.rays.size() ; i++)
    188     {
    189         // see sevent::add_simtrace for simtrace layout
    190
    191         quad4& p = bbr.rays[i];
    192         float3* ray_origin = p.v2() ;
    193         float3* ray_direction = p.v3() ;
    194         float t_min = p.q1.f.w ;
    195
    196         float4& isect = p.q0.f ;
    197         bool valid_isect = intersect_prim_alt<srpn_traits>(isect, root, plan0, itra0, parm0, t_min, *ray_origin, *ray_direction, dumpxyz ) ;
    198         if( valid_isect )
    199         {



For RPN/CBT agnosticism - change to passing first and last pointers
--------------------------------------------------------------------

::

     916 template <>
     917 TREE_FUNC
     918 void intersect_tree_alt<srpn_traits>(
     919     bool& valid_isect,
     920     float4& isect,
     921     const typename srpn_traits::NodePtr first,
     922     const typename srpn_traits::NodePtr last,
     923     const float4* plan0,
     924     const qat4* itra0,
     925     const sparm* parm,
     926     const float t_min,
     927     const float3& ray_origin,
     928     const float3& ray_direction,
     929     bool dumpxyz )
     930 {
     931     const int numNode = srpn_traits::GetNumNode(first, last);
     932     float propagate_epsilon = 0.0001f ;
     933 
     934     csg_span tr ;  // formerly tranche
     935     tr.curr = -1 ;
     936     csg_span_push( tr, 0, numNode , t_min );   // fullTree - offsets from first
     937 
     938     csg_isect csg ;
     939     csg.curr = -1 ;







