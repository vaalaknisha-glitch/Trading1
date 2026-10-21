/* Added by the bot panel to the Капитуляция / Ротация reports: click a column header to sort the table
   (click again to flip). Display only. The choice is remembered, the report reloads itself every minute. */
(()=>{
const KEY='rs:'+location.pathname, now=new Date();
let saved={};try{saved=JSON.parse(localStorage.getItem(KEY)||'{}');}catch(e){}
function val(td){
  const raw=(td?td.textContent:'').trim();
  let m=/^(\d\d)\.(\d\d)\.(\d{4})(?:\s+(\d\d):(\d\d))?/.exec(raw);  // 20.10.2026 [hh:mm]
  if(m)return Date.UTC(+m[3],m[2]-1,+m[1],+(m[4]||0),+(m[5]||0));
  m=/^(\d\d)\.(\d\d)\s+(\d\d):(\d\d)/.exec(raw);                     // 17.10 16:40 (this year, or last year for a later month)
  if(m){const y=now.getFullYear()-(+m[2]>now.getMonth()+2?1:0);return Date.UTC(y,m[2]-1,+m[1],+m[3],+m[4]);}
  const s=raw.replace(/[\s  ]/g,'').replace(/[−–]/g,'-').replace(',','.');
  m=/^[+-]?\d+(\.\d+)?/.exec(s);
  return m?parseFloat(m[0]):raw.toLowerCase();
}
function setup(table,idx){
  const rows=[...table.rows];if(rows.length<3)return;
  const head=rows[0];if(!head.cells.length||[...head.cells].some(c=>c.tagName!=='TH'))return;
  const body=head.parentNode,isData=r=>r!==head&&[...r.cells].some(c=>c.tagName==='TD');
  const arrows=()=>[...head.cells].forEach((th,i)=>{let a=th.querySelector('.rs-a');if(!a){a=document.createElement('span');a.className='rs-a';th.append(a);}
    const st=saved[idx];a.textContent=st&&st.col===i?(st.dir>0?' ↑':' ↓'):' ↕';a.style.opacity=st&&st.col===i?1:.35;});
  const apply=()=>{const st=saved[idx];if(!st)return;const data=[...table.rows].filter(isData);if(data.length<2)return;
    const tail=[...table.rows].filter(r=>r!==head&&!isData(r)&&r.sectionRowIndex>data[data.length-1].sectionRowIndex); // «Итого» stays last
    data.map((r,i)=>[r,i,val(r.cells[st.col])]).sort((a,b)=>{const x=a[2],y=b[2];
      const c=typeof x==='number'&&typeof y==='number'?x-y:typeof x==='number'?-1:typeof y==='number'?1:x.localeCompare(y,'ru',{numeric:true});
      return c*st.dir||a[1]-b[1];}).forEach(([r])=>data[0].parentNode.append(r));
    tail.forEach(r=>r.parentNode.append(r));};
  [...head.cells].forEach((th,i)=>{th.style.cursor='pointer';th.title='Сортировать, повторный клик меняет направление';
    th.addEventListener('click',()=>{const st=saved[idx],first=[...table.rows].find(isData);
      saved[idx]={col:i,dir:st&&st.col===i?-st.dir:(typeof val(first&&first.cells[i])==='number'?-1:1)};
      try{localStorage.setItem(KEY,JSON.stringify(saved));}catch(e){}arrows();apply();});});
  arrows();apply();
}
document.querySelectorAll('table').forEach(setup);
})();
