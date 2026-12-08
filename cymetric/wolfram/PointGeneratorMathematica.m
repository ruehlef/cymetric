(* ::Package:: *)

SamplePointsOnSphere[dimP_, numPts_] := Module[{randomPoints}, (
randomPoints=RandomVariate[NormalDistribution[], {numPts, dimP, 2}];
    randomPoints=randomPoints[[;;,;;,1]] + I randomPoints[[;;,;;,2]];
    randomPoints = Normalize /@ randomPoints;
    Return[randomPoints];
)];

    
PrintMsg[msg_,frontEnd_,verbose_]:=Module[{},(
If[verbose>0,
If[frontEnd,
Print[msg];
,
ClientLibrary`SetInfoLogLevel[];
ClientLibrary`info[msg];
ClientLibrary`SetErrorLogLevel[];
];
];
)];

getPointsOnCY[varsUnflat_,numParamsInPn_,dimPs_,params_,pointsOnSphere_,eqns_,precision_:20]:= Module[{subst, pts, i, j, a, b, res, maxPoss, absPts}, ( 
    subst={};
    pts={};
    For[j=1,j<=Length[dimPs],j++,
     AppendTo[subst,Table[varsUnflat[[j, a]]->Sum[params[[j,b]] pointsOnSphere[[j,b,a]],{b,Length[params[[j]]]}],{a,Length[varsUnflat[[j]]]}]];
     ];
    subst=Flatten[subst];
    (*Print[pointsOnSphere];Print[subst];*)
    (*res=Quiet[Solve[Table[eqns[[i]]==0,{i,Length[eqns]}]/.subst]];*)
    res=FindInstance[Table[eqns[[i]]==0, {i,Length[eqns]}]/.subst,Variables[Flatten[params]],Complexes,1000,WorkingPrecision->precision];
    pts=Chop[(varsUnflat/.subst)/.res];
    (*go to patch where largest coordinate is 1*)
absPts=Abs[pts];
    For[i=1,i<=Length[pts],i++,
     pts[[i]]=Chop[Flatten[Table[pts[[i,j]]/pts[[i,j,Ordering[absPts[[i,j]],-1][[1]]]],{j,Length[dimPs]}]]];
];
    Return[pts];
    )];

GeneratePointsForAssignmentM[numPts_,numParamsInPn_,varsUnflat_,dimPs_,eqns_,precision_,verbose_,frontEnd_]:=Module[{i,j,trial,params,pointsOnSphere,pointsOnCY,numPoints,numPtsPerSample,low,high},(
PrintMsg["Number of Parameters per P^n: "<>ToString[numParamsInPn],frontEnd,verbose];
Clear[t];
params=Table[Join[{1},Table[Subscript[t,j,k],{k,numParamsInPn[[j]]}]],{j,Length[numParamsInPn]}];
(*Do one trial run to find how many points you get from one intersection*)
numPtsPerSample=0;
For[trial=1,trial<=5&&numPtsPerSample==0,trial++,
pointsOnSphere=Table[SamplePointsOnSphere[dimPs[[i]]+1,numParamsInPn[[i]]+1],{i,Length[dimPs]}];
numPtsPerSample=Length[getPointsOnCY[varsUnflat,numParamsInPn,dimPs,params,pointsOnSphere,eqns,precision]];
];
If[numPtsPerSample==0,
PrintMsg["No points on the CY for "<>ToString[numParamsInPn]<>" parameters per P^n.",frontEnd,1];
Return[{{},0}];
];
PrintMsg["Number of points on CY from one ambient space intersection: "<>ToString[numPtsPerSample],frontEnd,verbose];

(*Now generate as many points as needed*)
numPoints=Ceiling[numPts/numPtsPerSample];
PrintMsg["Now generating "<>ToString[numPts]<>" points...",frontEnd,verbose];
pointsOnSphere=ParallelTable[SamplePointsOnSphere[dimPs[[i]]+1,numPoints (numParamsInPn[[i]]+1)],{i,Length[dimPs]},DistributedContexts->Automatic];

(*Create system of equations and solve it to find points on CY. Chunk j covers the intersections Floor[(j-1) numPoints/20]+1 to Floor[j numPoints/20], so every one is used exactly once*)
If[frontEnd,
    pointsOnCY={};
    Monitor[
    For[j=1,j<=20,j++,
    low=Floor[(j-1) numPoints/20]+1;
    high=Floor[j numPoints/20];
    pointsOnCY=Join[pointsOnCY,ParallelTable[getPointsOnCY[varsUnflat,numParamsInPn,dimPs,params,Table[pointsOnSphere[[i,p+(b-1) numPoints]],{i,Length[pointsOnSphere]},{b,1+numParamsInPn[[i]]}],eqns],{p,low,high},DistributedContexts->Automatic]];
    ];
    ,Row[{ProgressIndicator[5(j-1),{1,100}],ToString[5 (j-1)]<>"/100"},"   "]
   ];
    ,
    If[numPoints<=20*numPtsPerSample,
    pointsOnCY=ParallelTable[getPointsOnCY[varsUnflat,numParamsInPn,dimPs,params,Table[pointsOnSphere[[i,p+(b-1) numPoints]],{i,Length[pointsOnSphere]},{b,1+numParamsInPn[[i]]}],eqns],{p,numPoints},DistributedContexts->Automatic];
    ,
    (*Partition in order to provide progress feedback (WolframClient Library ignores messages from subkernels spawned from the kernel used in wl.evaluate(). This negatively impacts performance)*)
    pointsOnCY={};
    For[j=1,j<=20,j++,
    PrintMsg["Generated "<>ToString[5 (j-1)]<>"% of points",frontEnd,verbose];
    low=Floor[(j-1) numPoints/20]+1;
    high=Floor[j numPoints/20];
    pointsOnCY=Join[pointsOnCY,ParallelTable[getPointsOnCY[varsUnflat,numParamsInPn,dimPs,params,Table[pointsOnSphere[[i,p+(b-1) numPoints]],{i,Length[pointsOnSphere]},{b,1+numParamsInPn[[i]]}],eqns],{p,low,high},DistributedContexts->Automatic]];
    ];
    ];
];
PrintMsg["done.",frontEnd,verbose];
pointsOnCY=Flatten[pointsOnCY,1];
Return[{pointsOnCY,N[Length[pointsOnCY]/numPoints]}];
)];

GeneratePointsM[numPts_, dimPs_, coefficients_, exponents_, precision_:20,verbose_:0,frontEnd_:False,assignments_:Automatic]:=Module[{varsUnflat,vars,eqns,i,j,conf,start,col,totalDeg,numParamsInPn,numPerAssignment,res,pointsOnCY,labels,rootsPerIntersection},(
    varsUnflat=Table[Subscript[x, i, a], {i, Length[dimPs]}, {a, 0, dimPs[[i]]}];
    vars=Flatten[varsUnflat];
    (*Reconstruct equations*)
    eqns=Table[Sum[coefficients[[i,j]] Times@@(Power[vars,exponents[[i,j]]]),{j,Length[coefficients[[i]]]}],{i,Length[coefficients]}];
    (*Print[eqns];*)
(*Reconstruct the transpose configuration matrix / multi-degrees of each equation*)
    conf= {};
    For[i=1,i<=Length[coefficients],i++,
start=1;
col={};
For[j=1,j<=Length[dimPs],j++,
totalDeg=Plus@@exponents[[i,1,start;;start+dimPs[[j]]]];
AppendTo[col,totalDeg];
      start+=dimPs[[j]]+1;
      ];
AppendTo[conf, col];
];
PrintMsg["Configuration matrix: "<>ToString[Transpose[conf]],frontEnd,verbose];

(*With a list of parameter assignments (numParamsInPn vectors), sample the same number of points with each of them, so that the points follow the equal mixture of their sampling distributions. Returns the points, the (1-based) assignment each point was drawn with, and the average number of points per ambient space intersection for each assignment*)
If[assignments=!=Automatic,
numPerAssignment=Ceiling[numPts/Length[assignments]];
pointsOnCY={};
labels={};
rootsPerIntersection={};
For[i=1,i<=Length[assignments],i++,
res=GeneratePointsForAssignmentM[numPerAssignment,assignments[[i]],varsUnflat,dimPs,eqns,precision,verbose,frontEnd];
AppendTo[rootsPerIntersection,res[[2]]];
(*Keep a uniformly random subset of numPerAssignment points, so that every assignment contributes the same number*)
res=If[Length[res[[1]]]>numPerAssignment,RandomSample[res[[1]],numPerAssignment],res[[1]]];
pointsOnCY=Join[pointsOnCY,res];
labels=Join[labels,ConstantArray[i,Length[res]]];
];
Return[{pointsOnCY,labels,rootsPerIntersection}];
];

    (*Otherwise use a single assignment. Find lowest degree in each equation while ensuring that each equation gets at least one parameter*)
    (*Need to get points upon intersection with equations, i.e. we need as many parameters as equations*)
    (*We want the degree in the parameters to be as small as possible, while at the same time ensuring that each equation has at least one parameter such that it can be solved. Instead of finding the optimal configuration for this, we content ourselfs with finding a good one (which can be found much faster)*)
    (*In a first pass, make sure that each equation gets a parameter*)
    numParamsInPn=Table[1,{i,Length[dimPs]}];
    For[i=1,i<=Length[eqns]-Length[dimPs],i++,
If[Union[numParamsInPn*conf[[i]]]=={0},
numParamsInPn[[Ordering[conf[[i]], 1][[1]]]]++
];
];

(*Now make sure that we have as many parameters as equations*)
While[Length[eqns]>Plus@@numParamsInPn,
     For[i=1,i<=Length[eqns],i++,
     If[Length[eqns]==Plus @@ numParamsInPn, Break[];];
     numParamsInPn[[Ordering[conf[[i]], 1][[1]]]]++
     ];
];
While[Length[eqns]<Plus@@numParamsInPn,
	For[i=1, i<=Length[numParamsInPn],i++,
	If[numParamsInPn[[i]]<=0, Continue[];];
	numParamsInPn[[i]]--;
	If[Min[Transpose[conf . numParamsInPn]]==0,
	(*Not at least one parameter in each equation*)
	numParamsInPn[[i]]++;
	,
	Break[];
	];
    ];
];

(*Finally, we make sure that there are at most n parameters in each P^n*)
i=1;
While[i<=Length[numParamsInPn],
If[numParamsInPn[[i]]>dimPs[[i]],
For[j=1,j<=Length[numParamsInPn],j++,
If[numParamsInPn[[j]]>=dimPs[[j]],
Continue[];,
numParamsInPn[[j]]++; numParamsInPn[[i]]--; Break[];];
];
Continue[];
];
i++;
];
Return[{GeneratePointsForAssignmentM[numPts,numParamsInPn,varsUnflat,dimPs,eqns,precision,verbose,frontEnd][[1]],numParamsInPn}];
)];

GetPointsOnCYToric[dimCY_,CYpoly_,vars_,sections_,patchMasks_,sectionMonoms_,GLSMcharges_,precision_]:=Module[{a,i,j,k,l,dimPs,numEqnsInPn,coeffs,polys,polyTerms,relResidual,needsRobustSolve,chart,gauge,freeVars,sols,pts,patchCoordsList,patchMats,patchMatInverses,patchCoords,logLambda,scalings,tmpPts,timeoutResult,maxResidual=10^-8},(
(*Intersect the CY with dimCY random hyperplane sections of the Kahler cone line bundles. The equations are
  solved directly for the toric coordinates in an affine chart, so neither the relations among the sections
  (whose lattice basis has spurious components with vanishing sections) nor an inversion sections->toric
  coordinates (Log is multivalued) is needed.*)
dimPs=Table[Length[sections[[i]]],{i,Length[sections]}];
numEqnsInPn=Table[1,{i,Length[dimPs]}];

(*Precompute the per-patch charge matrices and their inverses for log-linear GLSM rescaling*)
patchCoordsList=Table[Flatten[Position[patchMasks[[i]],1]],{i,Length[patchMasks]}];
patchMats=Table[Transpose[GLSMcharges[[All,patchCoordsList[[i]]]]],{i,Length[patchMasks]}];
patchMatInverses=Table[
  Quiet[Check[Inverse[patchMats[[i]]],PseudoInverse[patchMats[[i]]]]],
  {i,Length[patchMasks]}
];

(*Affine chart of a random maximal cone: setting the coordinates of the rays outside the cone to 1 fixes the
  GLSM scalings, and the remaining dimCY+1 coordinates are affine coordinates on the chart. Generic
  intersection points lie in the open torus, hence in every chart, so the choice does not bias the sample.*)
chart=RandomInteger[{1,Length[patchMasks]}];
gauge=Thread[Pick[vars,patchMasks[[chart]],1]->1];
freeVars=Pick[vars,patchMasks[[chart]],0];

(*Equations: the CY and random linear combinations of the sections, distributed over the line bundles*)
polys={CYpoly};
For[i=1,i<=dimCY,i++,
For[j=1,j<=Length[sections],j++,
If[numEqnsInPn[[j]]>=dimPs[[j]],Continue[];];
coeffs=RandomVariate[NormalDistribution[],{Length[sectionMonoms[[j]]],2}];
AppendTo[polys,(coeffs[[All,1]]+I coeffs[[All,2]]) . sectionMonoms[[j]]];
numEqnsInPn[[j]]+=1;
Break[];
];
];
polys=Expand[polys/.gauge];
polyTerms=If[Head[#]===Plus,List@@#,{#}]&/@polys;

(*Largest relative residual |p|/sum|terms of p| over all equations at a solution*)
relResidual[sol_]:=Module[{t=polyTerms/.sol},Max[Abs[Total/@t]/(Total/@Abs[t])]];
(*Machine-precision NSolve occasionally returns a root twice and misses another one, which biases the sample*)
needsRobustSolve[s_]:=Length[s]==0||Length[DeleteDuplicates[Table[freeVars/.s[[i]],{i,Length[s]}],Norm[#1-#2]<=10^-6 Max[1,Norm[#1]]&]]<Length[s]||AnyTrue[s,relResidual[#]>maxResidual&];

timeoutResult=TimeConstrained[
  sols=DeleteCases[Quiet[NSolve[Thread[polys==0],freeVars]],{}];
  If[needsRobustSolve[sols],
    sols=DeleteCases[Quiet[NSolve[Thread[polys==0],freeVars,Method->"EndomorphismMatrix"]],{}];
  ];
  (*Drop whatever is still bad after the robust solve*)
  sols=Select[sols,relResidual[#]<=maxResidual&];
  pts=DeleteDuplicates[Table[(vars/.gauge)/.sols[[i]],{i,Length[sols]}],Norm[#1-#2]<=10^-6 Max[1,Norm[#1]]&];
  "success"
,30,$Failed];

If[timeoutResult===$Failed,
  Return[{{},numEqnsInPn-Table[1,{i,Length[numEqnsInPn]}]}];
];

(*Move each point to its canonical patch (largest coordinate = 1) via log-linear GLSM rescaling*)
Do[
Do[
patchCoords=patchCoordsList[[i]];
(*Skip the patch if any coordinate we'd normalize against is zero*)
If[AnyTrue[pts[[l,patchCoords]],#==0&],Continue[];];
logLambda=patchMatInverses[[i]] . (-Log[pts[[l,patchCoords]]]);
scalings=Exp[logLambda . GLSMcharges];
tmpPts=scalings*pts[[l]];
If[Max[Abs[tmpPts]]<=1+10^-8,
pts[[l]]=Chop[tmpPts];
Break[];
];
,{i,1,Length[patchMasks]}];
,{l,1,Length[pts]}];
Return[{pts,numEqnsInPn-Table[1,{i,Length[numEqnsInPn]}]}];
)];

GenerateToricPointsM[numPts_,dimCY_,coefficients_,exponents_,sections_,sectionRelationCoeffs_,sectionRelationExps_,patchMasks_,GLSMcharges_,precision_:10,verbose_:0,frontEnd_:False]:=Module[{vars,CYpoly,i,j,sectionMonoms,numPoints,pointsOnCY,numPtsPerSample,numEqnsInPn},(
(*sectionRelationCoeffs and sectionRelationExps are no longer used (GetPointsOnCYToric works in the toric
  coordinates directly); they are kept so that existing callers do not break.*)
vars=Table[Subscript[x,i],{i,Length[First[exponents]]}];
CYpoly=coefficients . Table[Times@@(vars^exponents[[i]]),{i,Length[exponents]}];
sectionMonoms=Table[Table[Times@@(vars^sections[[i,j]]),{j,Length[sections[[i]]]}],{i,Length[sections]}];

(*Distribute the helper once so parallel calls do not re-serialize the context*)
DistributeDefinitions[GetPointsOnCYToric];
ParallelEvaluate[
  Off[ParallelDo::subpar, ParallelTable::subpar, 
      ParallelMap::subpar, ParallelCombine::subpar, ParallelSum::subpar]
];

{pointsOnCY,numEqnsInPn}=GetPointsOnCYToric[dimCY,CYpoly,vars,sections,patchMasks,sectionMonoms,GLSMcharges,precision];

pointsOnCY=ParallelTable[GetPointsOnCYToric[dimCY,CYpoly,vars,sections,patchMasks,sectionMonoms,GLSMcharges,precision][[1]],{p,10},DistributedContexts->Automatic];
If[Length[DeleteCases[Table[Length[pointsOnCY[[i]]],{i,Length[pointsOnCY]}],0]]==0,
  PrintMsg["All trial runs returned 0 points; aborting.", frontEnd, verbose];
  Return[{{}, numEqnsInPn}]
];
numPtsPerSample=Min[DeleteCases[Table[Length[pointsOnCY[[i]]],{i,Length[pointsOnCY]}],0]];
PrintMsg["Number of points on CY from one ambient space intersection: "<>ToString[numPtsPerSample],frontEnd,verbose];
pointsOnCY=Flatten[pointsOnCY,1];
numPoints=Ceiling[numPts/numPtsPerSample];
PrintMsg["Now generating "<>ToString[numPts]<>" points...",frontEnd,verbose];

If[frontEnd,
    pointsOnCY={};
    Monitor[
    For[j=1,j<=20,j++,
    pointsOnCY=Join[pointsOnCY,ParallelTable[GetPointsOnCYToric[dimCY,CYpoly,vars,sections,patchMasks,sectionMonoms,GLSMcharges,precision][[1]],{p,Ceiling[numPoints/20]},DistributedContexts->Automatic]];
    ];
    ,Row[{ProgressIndicator[5(j-1),{1,100}],ToString[5(j-1)]<>"/100"},"   "]
   ];
    ,
    If[numPoints<=20*numPtsPerSample,
    pointsOnCY=ParallelTable[GetPointsOnCYToric[dimCY,CYpoly,vars,sections,patchMasks,sectionMonoms,GLSMcharges,precision][[1]],{p,numPoints},DistributedContexts->Automatic];
    ,
    pointsOnCY={};
    For[j=1,j<=20,j++,
    PrintMsg["Generated "<>ToString[5(j-1)]<>"% of points",frontEnd,verbose];
    pointsOnCY=Join[pointsOnCY,ParallelTable[GetPointsOnCYToric[dimCY,CYpoly,vars,sections,patchMasks,sectionMonoms,GLSMcharges,precision][[1]],{p,Ceiling[numPoints/20]},DistributedContexts->Automatic]];
    ];
    ];
];
PrintMsg["done.",frontEnd,verbose];
pointsOnCY=Flatten[pointsOnCY,1];
If[Length[pointsOnCY]>numPts,pointsOnCY=pointsOnCY[[1;;numPts]]];
Return[{pointsOnCY,numEqnsInPn}];
)];
