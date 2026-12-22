"use strict";
const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {blend, readout, wave} = require("../demo.js");
const read = name => fs.readFileSync(path.join(__dirname,"..",name),"utf8");
const letters = ["A","B","C","D"];

test("zero strength leaves the input unchanged for every operation",()=>{
  for(const op of ["manipulation","injection","anonymization"]){
    const {input,edited}=blend(op,"D","A",0);
    assert.deepEqual(edited,input);
  }
});
test("injection adds only the chosen pattern",()=>{
  const {input,edited}=blend("injection","A","C",.76);
  assert.equal(readout(input),"No trace");
  assert.deepEqual(edited,[0,0,.76,0]);
});
test("all source and target pairs preserve the mass of the mixture",()=>{
  for(const s of letters) for(const t of letters) {
    if(s===t) continue;
    for(let k=0;k<=100;k++){
      const {input,edited}=blend("manipulation",s,t,k/100);
      assert.equal(readout(input),"Pattern "+s);
      assert.equal(edited.reduce((a,b)=>a+b,0),1);
      if(k===100) assert.equal(readout(edited),"Pattern "+t);
    }
  }
  assert.equal(readout(blend("manipulation","A","B",.5).edited),"A / B tie");
});
test("anonymization reaches a centroid, not a blank layer",()=>{
  for(const s of letters) {
    const {edited}=blend("anonymization",s,"C",1);
    assert.deepEqual(edited,[.25,.25,.25,.25]);
    assert.equal(readout(edited),"Balanced");
    assert.ok(edited[letters.indexOf(s)]>0);
  }
});
test("synthetic wave directions are orthogonal at the canvas resolution",()=>{
  const gram=letters.map(()=>letters.map(()=>0));
  for(let x=0;x<576;x++) for(let y=0;y<432;y++){
    const w=wave(x/576,y/432);
    for(let i=0;i<4;i++) for(let j=0;j<4;j++) gram[i][j]+=w[i]*w[j]/(576*432);
  }
  for(let i=0;i<4;i++) for(let j=0;j<4;j++)
    assert.ok(Math.abs(gram[i][j]-(i===j?.5:0))<1e-8);
});
test("the website, attribution and citation agree",()=>{
  const html=read("index.html"), text=read("README.md"), bib=read("citation.bib").trim();
  assert.ok(html.includes(bib) && text.includes(bib));
  const names=Array.from(html.matchAll(/name="citation_author" content="([^"]+)"/g),m=>m[1]);
  assert.deepEqual(names,["Chi Liu","Hui Xu","Sheng Shen","Huajie Chen","Congcong Zhu",
    "Tianqing Zhu","Wanlei Zhou","Youyang Qu","Longxiang Gao"]);
  for(const item of [html,text,read("COPYRIGHT.md")]){
    for(const s of ["Grinlab","澳门城市大学数据科学学院","City University of Macau","All rights reserved."])
      assert.ok(item.includes(s));
  }
  const ids=[...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
  assert.equal(ids.length,new Set(ids).size);
  for(const ref of html.matchAll(/(?:src|href)="([^"]+)"/g)){
    if(ref[1].startsWith("#")) assert.ok(ids.includes(ref[1].slice(1)));
    else if(ref[1].startsWith("https://")) assert.match(ref[1],/^https:\/\/github\.com\/MakieHsu\/Causal-FLIP\/(tree\/main\/code|blob\/main\/code\/LICENSE)$/);
    else assert.ok(fs.existsSync(path.join(__dirname,"..",ref[1])));
  }
});
test("Code opens the research directory and the browser demo stays local",()=>{
  const html=read("index.html"),readme=read("README.md");
  assert.match(html,/class="secondary source-link" href="https:\/\/github\.com\/MakieHsu\/Causal-FLIP\/tree\/main\/code">.*Code<\/a>/);
  assert.doesNotMatch(html,/<(?:link|img|script)\b[^>]*?(?:href|src)="https?:/);
  assert.ok(readme.includes("[Code](code/)"));
  for(const file of ["code/README.md","code/LICENSE","code/main.py","code/configs/paper_protocol.yaml","code/train_protocol.py"]){
    assert.ok(read(file).length>0);
  }
  assert.ok(read("COPYRIGHT.md").includes("code/LICENSE"));
  assert.ok(read("code/LICENSE").includes("Attribution-NonCommercial-ShareAlike 4.0"));
});
test("the demo has no upload, analytics, remote assets or inference service",()=>{
  const site=read("index.html")+read("styles.css")+read("demo.js");
  assert.doesNotMatch(site,/type="file"|<iframe|fetch\(|XMLHttpRequest|WebSocket|sendBeacon|FormData|localStorage|sessionStorage|https?:\/\/(?!github\.com\/)/i);
});
test("the byline, institutional markers and correspondence match the manuscript",()=>{
  const html=read("index.html"), readme=read("README.md");
  const names=Array.from(html.matchAll(/name="citation_author" content="([^"]+)"/g),m=>m[1]);
  const institutions=[1,1,2,1,1,1,1,3,3];
  for(const text of [readme,html]){
    const offsets=names.map((name,i)=>text.indexOf(name+"<sup>"+institutions[i]+"</sup>"));
    assert.ok(offsets.every((offset,i)=>offset>=0 && (i===0 || offsets[i-1]<offset)));
    for(const line of ["<sup>1</sup> Faculty of Data Science, City University of Macau",
      "<sup>2</sup> Torrens University Australia",
      "<sup>3</sup> Qilu University of Technology (Shandong Academy of Sciences)",
      "Corresponding author · Tianqing Zhu"]) assert.ok(text.includes(line));
    assert.ok(text.includes("@unpublished{liu2026causalflip"));
  }
});
test("the verifier description and synthetic illustration distinguish their measurements",()=>{
  for(const text of [read("index.html"),read("README.md")]){
    assert.match(text,/Table VII, the independently trained verifier FusionDetect [^.]+each edited image\./);
    assert.match(text,/target hit rate/);
    assert.match(text,/original-source exposure rate/);
    assert.match(text,/real-image class is excluded/);
    assert.match(text,/slider sets the mixture directly/);
    assert.match(text,/strongest pattern or a tie/);
    assert.match(text,/nearest population mean/);
    assert.match(text,/target (?:decision|label) alone cannot establish/i);
  }
  const {edited}=blend("manipulation","A","B",.65);
  assert.equal(readout(edited),"Pattern B");
  assert.ok(edited[0]>0);
});
test("the original Figure 1 is the only manuscript illustration in the page",()=>{
  const html=read("index.html");
  const image=fs.readFileSync(path.join(__dirname,"..","assets","figure-1.png"));
  assert.equal(image.readUInt32BE(16),1422);
  assert.equal(image.readUInt32BE(20),1429);
  assert.equal(require("node:crypto").createHash("sha256").update(image).digest("hex"),
    "90f469477a1a4eb001e8362c638cd715ca31c2ac619579e9d3d287d680723dd1");
  assert.ok(read("README.md").includes('src="assets/figure-1.png"'));
  assert.equal(html.match(/src="assets\/figure-1\.png"/g).length,2);
  assert.match(html,/<dialog id="figure-viewer"[\s\S]*?<form method="dialog"[\s\S]*?<\/dialog>/);
  assert.equal(html.match(/aria-controls="figure-viewer"/g).length,2);
});
test("paper equations agree with the method and three propositions",()=>{
  const html=read("index.html"),readme=read("README.md");
  const eq=[...html.matchAll(/class="paper-formula" id="eq-(\d+)">([\s\S]*?)<span>\((\d+)\)<\/span>/g)];
  assert.deepEqual(eq.map(m=>m[1]),["3","14","17","20"]);
  const symbols=eq.map(([_,id,body,label])=>{
    assert.equal(id,label);
    assert.ok(readme.includes("("+id+")"));
    assert.ok(body.includes("aria-label="));
    return body.replace(/<[^>]*>|\s/g,"").replace("&gt;",">");
  });
  assert.deepEqual(symbols,["xcf=Gθ(ξobs,zc,zf′)","I(Zf;C)≤δ,I(Zf;C∣S)≤δ+β(pe)",
    "Pr(S^≠S)≤min{1,(Kcls−1)exp(−Δ28σf2)}","Δ>2(ϵref+ϵgen)"]);
  assert.ok(html.includes("<mfrac><msup><mi>Δ</mi><mn>2</mn></msup><mrow><mn>8</mn><msubsup><mi>σ</mi><mi>f</mi><mn>2</mn></msubsup></mrow></mfrac>"));
  assert.equal((readme.match(/^\$\$$/gm)||[]).length,8);
});

test("README equation delimiters survive GitHub Markdown processing",()=>{
  const blocks=[...read("README.md").matchAll(/\$\$\n([\s\S]+?)\n\$\$/g)].map(m=>m[1]);
  assert.equal(blocks.length,4);
  // Markdown consumes backslashes before literal braces before the math renderer runs.
  const parsed=blocks.map(tex=>tex.replace(/\\([{}])/g,"$1"));
  for(const tex of parsed) assert.doesNotMatch(tex,/\\(?:left|right)\s*[{}]/);
  assert.ok(parsed[2].includes("\\min\\left\\lbrace 1,"));
  assert.ok(parsed[2].endsWith("\\right)\\right\\rbrace."));
});
