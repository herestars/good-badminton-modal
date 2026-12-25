// Render the court on a fixed pixel grid so resizing never changes its texture.
(() => {
  const ctx = document.getElementById('trajectory').getContext('2d');
  let seed = 127;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  const pixel = (x, y, intensity, size = 3) => {
    ctx.fillStyle = intensity > .88 ? '#baff89' : intensity > .58 ? '#77ed60' :
      intensity > .35 ? '#37ad49' : intensity > .18 ? '#18672e' : '#0e351b';
    ctx.fillRect(Math.round(x/4)*4, Math.round(y/4)*4, size, size);
  };
  const project = (u,v) => [500 + 340*u + 137*v, 197 - 40*u + 58*v];
  for(let i=0; i<14500; i++){
    const u = random()*2-1, v = random()*2-1;
    const [x,y] = project(u,v);
    if(random() < .19) pixel(x,y,random()*.28);
    if(random() < .05) pixel(x,y+10,random()*.22);
  }
  function stripe(u,v,du,dv,brightness) {
    const length = Math.hypot(du*340,dv*137);
    for(let i=0;i<length;i+=2){
      pixel(...project(u+du*i/length,v+dv*i/length), brightness*(.35+random()*.65));
    }
  }
  for(const sign of [-1,1]){
    for(const x of [1,.89,.29]) stripe(sign*x,-1,0,2,x===1 ? 1 : .52);
    stripe(-1,sign,2,0,1);
    stripe(-1,.84*sign,2,0,.58);
    stripe(sign*.29,0,sign*.71,0,.54);
  }
  for(let i=0;i<=68;i++){
    const [x,y] = project(0,i/34-1);
    for(let h=0;h<=60;h+=4){
      if(i===0 || i===68 || h===60) pixel(x,y-h,.55+random()*.5);
      else if(h>=24) pixel(x,y-h,random()*.42,2);
    }
  }
  // A sampled arc, with a progressively tighter trail near the shuttle.
  for(let i=0;i<=680;i++){
    const t=i/680, x=190+580*t, y=224-590*t+486*t*t;
    const spread=1+15*(1-t);
    pixel(x,y+(random()-.5)*spread,random()*.65+.2);
    pixel(x,y+random()*spread*2,random()*.38,2);
  }
  ctx.save();
  ctx.translate(776,124);
  ctx.rotate(.57);
  ctx.clearRect(-64,-30,84,60);
  for(let x=-60;x<=14;x+=3){
    for(let y=-27;y<=27;y+=3){
      const edge=8-x*.32;
      const cork = x>=0 && x*x+y*y<145;
      const feathers = x<=-9 && Math.abs(y)<=edge &&
        (x<-55 || x>=-12 || Math.abs(y/edge*2-Math.round(y/edge*2))<.18);
      if(cork || feathers){
        ctx.fillStyle = cork ? '#d5ffb6' : random()>.4 ? '#89f772' : '#48be44';
        ctx.fillRect(x,y,2.8,2.8);
      }
    }
  }
  ctx.restore();
})();
