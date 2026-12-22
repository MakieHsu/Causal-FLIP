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
    else assert.ok(fs.existsSync(path.join(__dirname,"..",ref[1])));
  }
});
test("the demo has no upload, analytics, remote assets or inference service",()=>{
  const site=read("index.html")+read("styles.css")+read("demo.js");
  assert.doesNotMatch(site,/type="file"|<iframe|fetch\(|XMLHttpRequest|WebSocket|sendBeacon|FormData|localStorage|sessionStorage|https?:\/\/(?!github\.com\/)/i);
});
