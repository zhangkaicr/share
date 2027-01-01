var PARTS = null;
var CHAPTERS = [{"i": 0, "title": "前言与附录导读", "part": "导读", "file": "ch00.html"}, {"i": 1, "title": "第 1 章 事件史与生存数据", "part": "基础与数据", "file": "ch01.html"}, {"i": 2, "title": "第 2 章 单样本数据：非参数估计", "part": "基础与数据", "file": "ch02.html"}, {"i": 3, "title": "第 3 章 比例风险与 Cox 回归", "part": "Cox 回归与扩展", "file": "ch03.html"}, {"i": 4, "title": "第 4 章 协变量与回归", "part": "Cox 回归与扩展", "file": "ch04.html"}, {"i": 5, "title": "第 5 章 Poisson 回归", "part": "Cox 回归与扩展", "file": "ch05.html"}, {"i": 6, "title": "第 6 章 Cox 回归进阶", "part": "Cox 回归与扩展", "file": "ch06.html"}, {"i": 7, "title": "第 7 章 登记型生存数据模型", "part": "大数据与参数模型", "file": "ch07.html"}, {"i": 8, "title": "第 8 章 参数模型", "part": "大数据与参数模型", "file": "ch08.html"}, {"i": 9, "title": "第 9 章 多变量生存模型（Frailty）", "part": "进阶主题", "file": "ch09.html"}, {"i": 10, "title": "第 10 章 因果与匹配", "part": "进阶主题", "file": "ch10.html"}, {"i": 11, "title": "第 11 章 竞争风险模型", "part": "进阶主题", "file": "ch11.html"}];

function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}

function buildToc(cur){
  var nav = document.getElementById('toc');
  if(!nav) return;
  var html = '';
  var lastPart = null;
  CHAPTERS.forEach(function(c){
    if(c.part !== lastPart){
      html += '<div class="part">' + esc(c.part) + '</div>';
      lastPart = c.part;
    }
    html += '<a class="toc-item' + (cur === c.i ? ' active' : '') + '" href="' + c.file + '" data-title="' + esc(c.title.toLowerCase()) + '">' +
            '<span class="toc-num">' + String(c.i).padStart(2,'0') + '</span>' + esc(c.title) + '</a>';
  });
  nav.innerHTML = html;
  var filter = document.getElementById('toc-filter');
  if(filter){
    filter.addEventListener('input', function(){
      var q = filter.value.trim().toLowerCase();
      var items = nav.querySelectorAll('.toc-item');
      var heads = nav.querySelectorAll('.part');
      for(var j=0;j<items.length;j++){
        items[j].style.display = (!q || items[j].dataset.title.indexOf(q) >= 0 || String(items[j].textContent).indexOf(q) >= 0) ? '' : 'none';
      }
      for(var k=0;k<heads.length;k++){ heads[k].style.display = q ? 'none' : ''; }
    });
  }
  if(cur !== null){
    var act = nav.querySelector('.active');
    if(act && act.scrollIntoView) act.scrollIntoView({block:'center'});
  }
}

function bookInit(cur){
  buildToc(cur);
  var menu = document.getElementById('menu-btn');
  var sidebar = document.querySelector('.sidebar');
  var backdrop = document.getElementById('backdrop');
  if(menu){
    menu.addEventListener('click', function(){
      sidebar.classList.toggle('open');
      if(backdrop) backdrop.classList.toggle('show');
    });
  }
  if(backdrop){
    backdrop.addEventListener('click', function(){
      sidebar.classList.remove('open'); backdrop.classList.remove('show');
    });
  }
  if(cur !== null){
    var prev = document.getElementById('prev-link');
    var next = document.getElementById('next-link');
    if(cur > 0 && prev){ prev.href = CHAPTERS[cur-1].file; prev.textContent = '← ' + String(cur-1).padStart(2,'0') + ' ' + CHAPTERS[cur-1].title; }
    if(cur < CHAPTERS.length-1 && next){ next.href = CHAPTERS[cur+1].file; next.textContent = String(cur+1).padStart(2,'0') + ' ' + CHAPTERS[cur+1].title + ' →'; }
  }
}
