let columns=[], lastResults=null;
async function api(path, body=null, isForm=false){
 const opts={method:body?"POST":"GET"};
 if(body){opts.body=isForm?body:JSON.stringify(body);if(!isForm)opts.headers={"Content-Type":"application/json"};}
 const r=await fetch(path,opts);const data=await r.json();if(!r.ok)throw new Error(data.error||"Request failed");return data;
}
function status(id,msg,type=""){const el=document.getElementById(id);el.className="status "+type;el.textContent=msg;}
function selectedFeatures(){return [...document.querySelectorAll(".feature input:checked")].map(x=>x.value);}
function commonBody(){return {features:selectedFeatures(),max_rows:Math.max(100,Math.min(2000,Number(document.getElementById("maxRows").value)||1000))};}
async function uploadDataset(){
 const file=document.getElementById("csvFile").files[0];if(!file){status("uploadStatus","Choose a CSV file first.","error");return;}
 const form=new FormData();form.append("file",file);status("uploadStatus","Uploading dataset...");
 try{
  const d=await api("/api/upload",form,true);columns=d.columns;
  status("uploadStatus",`Uploaded ${d.filename}: ${d.rows.toLocaleString()} rows, ${columns.length} columns.`,"success");
  const area=document.getElementById("featureArea");area.innerHTML="";
  columns.forEach(c=>{const label=document.createElement("label");label.className="feature";const cb=document.createElement("input");cb.type="checkbox";cb.value=c.name;
   const skip=["id","patient","name","disorder","diagnosis","disease","target","class","label","result"].some(w=>c.name.toLowerCase().includes(w));
   cb.checked=!skip;label.append(cb,document.createTextNode(`${c.name} (${c.dtype}) · missing ${c.missing}`));area.append(label);});
  renderTable("preview",d.preview.slice(0,8));
 }catch(e){status("uploadStatus",e.message,"error");}
}
async function preprocessData(){try{status("preprocessStatus","Preprocessing...");const d=await api("/api/preprocess",commonBody());status("preprocessStatus",`${d.message} ${d.rows_used}/${d.original_rows} rows; ${d.encoded_feature_count} encoded features. Numeric: median imputation + standardization. Categorical: mode imputation + one-hot encoding.`,"success");}catch(e){status("preprocessStatus",e.message,"error");}}
async function generateDendrogram(){try{status("dendroStatus","Building Ward dendrogram...");const d=await api("/api/dendrogram",commonBody());document.getElementById("dendrogramImage").src="data:image/png;base64,"+d.image;status("dendroStatus",`Dendrogram generated using ${d.rows_used} records.`,"success");}catch(e){status("dendroStatus",e.message,"error");}}
async function generateGroups(){try{status("clusterStatus","Generating groups...");const b=commonBody();b.n_clusters=Number(document.getElementById("clusterCount").value);b.algorithm=document.getElementById("algorithm").value;const d=await api("/api/cluster",b);lastResults=d;
 const m=d.metrics;document.getElementById("metrics").innerHTML=[["Records used",d.rows_used],["Silhouette",fmt(m.silhouette)],["Calinski–Harabasz",fmt(m.calinski_harabasz)],["Davies–Bouldin",fmt(m.davies_bouldin)]].map(([a,v])=>`<div class="metric">${a}<strong>${v}</strong></div>`).join("");
 renderTable("groupInfo",d.group_sizes);renderTable("profiles",d.profiles);renderTable("patientTable",d.patients);
 document.getElementById("downloadBtn").classList.remove("hidden");status("clusterStatus",`${b.algorithm==="ward"?"Ward Hierarchical":"K-Means"} completed: ${d.n_clusters} groups from ${d.rows_used} records.`,"success");
 }catch(e){status("clusterStatus",e.message,"error");}}
function fmt(v){return v===null||v===undefined?"N/A":v;}
function renderTable(id,rows){const el=document.getElementById(id);if(!rows||!rows.length){el.innerHTML="<p class='muted'>No data available.</p>";return;}const keys=Object.keys(rows[0]);let html="<table><thead><tr>"+keys.map(k=>`<th>${escapeHtml(k)}</th>`).join("")+"</tr></thead><tbody>";rows.forEach(row=>{html+="<tr>"+keys.map(k=>`<td>${escapeHtml(row[k]===null?"":String(row[k]))}</td>`).join("")+"</tr>";});el.innerHTML=html+"</tbody></table>";}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));}
function downloadResults(){if(!lastResults)return;const rows=lastResults.patients;if(!rows.length)return;const keys=Object.keys(rows[0]);const csv=[keys.join(","),...rows.map(r=>keys.map(k=>'"'+String(r[k]??"").replace(/"/g,'""')+'"').join(","))].join("\n");const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));a.download="genetic_patient_groups.csv";a.click();URL.revokeObjectURL(a.href);}
async function exploreCounts(){try{status("exploreStatus","Evaluating cluster counts...");const b=commonBody();b.max_k=Number(document.getElementById("maxK").value);const d=await api("/api/explore",b);renderTable("exploreTable",d.results);status("exploreStatus",`Evaluated ${d.results.length} algorithm/group-count combinations on ${d.rows_used} records.`,"success");}catch(e){status("exploreStatus",e.message,"error");}}
async function compareAlgorithms(){try{status("compareStatus","Comparing algorithms...");const b=commonBody();b.n_clusters=Number(document.getElementById("clusterCount").value);const d=await api("/api/compare",b);const rows=Object.entries(d.comparison).map(([algo,v])=>({algorithm:algo,...v.metrics,group_sizes:JSON.stringify(v.group_sizes)}));renderTable("compareTable",rows);status("compareStatus",`Both algorithms evaluated with k=${d.n_clusters} on the same ${d.rows_used} processed records.`,"success");}catch(e){status("compareStatus",e.message,"error");}}
