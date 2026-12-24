// Run from the project root using Node and playwright-core with installed Chrome.
const { chromium } = require('playwright-core')
const { python, startServer, config, cleanup } = require('./browser_server.cjs')
const fs = require('node:fs')
const delay = ms => new Promise(resolve => setTimeout(resolve, ms))
async function run() {
  const dir = process.argv[2] || '.local-data/check-'+Date.now()
  if(fs.existsSync(dir)) throw Error('Укажите новый каталог для результата')
  fs.mkdirSync(dir, {recursive:true})
  process.env.FM_PAUSE_FIRST = dir+'/pause'
  const base = await startServer(15173, 18000, 'tools.cameras')
  const browser = await chromium.launch({channel:'chrome'})
  const result = {chrome:browser.version(), config, date:new Date(), errors:[], views:{}, passed:false}
  try {
    const page = await browser.newPage({viewport:{width:1440,height:900}})
    page.setDefaultTimeout(15000)
    page.on('pageerror', e=>result.errors.push(e.message))
    const counts = {}, retries = {}
    const assert = require('node:assert/strict')
    page.on('websocket', ws=>{
      if(!ws.url().includes('/api/')) return
      let key
      ws.on('framesent',({payload})=>{
        const msg=JSON.parse(payload)
        if(msg.url) key=new URL(msg.url).pathname
      })
      ws.on('framereceived',({payload})=>{
        const msg=JSON.parse(payload)
        if(msg.type==='reconnecting') retries[key]=(retries[key]||0)+1
        if(msg.analyzed) counts[key]=(counts[key]||0)+1
      })
    })
    await page.goto(base,{waitUntil:'domcontentloaded',timeout:45000})
    const button = name=>page.getByRole('button',{name,exact:true})
    await button('Онлайн-поток').waitFor()
    const snapshots = ()=>page.locator('img.mjpeg-preview').evaluateAll(imgs=>imgs.map(img=>img.naturalWidth?img.src:null))
    async function check(id) {
      await delay(1250)
      const first=await snapshots()
      await delay(750)
      const second=await snapshots()
      result.views[id]={loaded:second.filter(Boolean).length, changed:second.filter((v,i)=>v&&first[i]&&v!==first[i]).length}
      await page.screenshot({path:dir+'/'+id+'.jpg',quality:80})
      console.log(id,result.views[id])
    }
    await check(0)
    for(let i=1;i<=20;i++){
      await button(i===1?'Онлайн-поток':'Добавить поток').click()
      await page.locator('#stream-url').fill('http://127.0.0.1:8765/'+i+'.mjpg')
      await button('Подключить').click()
      await page.locator('#stream-url').waitFor({state:'detached'})
      if([1,2,4,9,20].includes(i)) await check(i)
    }
    const runtime=await page.evaluate(async()=>{
      const response=await fetch('/api/runtime',{signal:AbortSignal.timeout(5000)})
      return {status:response.status,provider:(await response.json()).cpuProvider}
    })
    result.runtime=runtime.status
    result.cpuProvider=runtime.provider
    if(config.openvino) assert.equal(result.cpuProvider,'OpenVINO-CPU')
    await button('Запустить анализ').click()
    await delay(3000)
    const before={...counts}
    await check('analysis')
    result.analyzedDelta=Array.from({length:20},(_,i)=>{
      const key='/'+(i+1)+'.mjpg'
      return (counts[key]||0)-(before[key]||0)
    })
    const waitFor = async predicate=>{
      const start=Date.now()
      while(!predicate() && Date.now()-start<10000) await delay(100)
      return predicate()?Date.now()-start:null
    }
    const vector=()=>Array.from({length:20},(_,i)=>counts['/'+(i+1)+'.mjpg']||0)
    if(await waitFor(()=>vector().every(n=>n>0))===null) throw Error('Не получены события анализа')
    await delay(5000)
    const initial=vector()
    const start=performance.now()
    result.samples=[]
    for(let i=1;i<=30;i++){
      await delay(Math.max(0,i*1000-(performance.now()-start)))
      result.samples.push({ms:performance.now()-start,frames:vector().map((n,j)=>n-initial[j])})
    }
    const end=result.samples.at(-1)
    result.fps=end.frames.map(n=>n*1000/end.ms)
    await check('steady')
    fs.writeFileSync(dir+'/partial.json',JSON.stringify(result,null,2))
    const first='/1.mjpg'
    const prior=retries[first]||0
    const second=counts['/2.mjpg']
    fs.writeFileSync(process.env.FM_PAUSE_FIRST,'')
    try {
      result.disconnectMs=await waitFor(()=>retries[first]>prior)
      await delay(500)
      await page.screenshot({path:dir+'/disconnect.jpg'})
      result.neighbor=counts['/2.mjpg']-second
    } finally { fs.unlinkSync(process.env.FM_PAUSE_FIRST) }
    const last=counts[first]
    result.recoveredMs=await waitFor(()=>counts[first]>last)
    await button('Остановить').click()
    const stopped=Date.now()
    await check('stop')
    const previous=await snapshots()
    do {
      await delay(250)
      const now=await snapshots()
      if(now.length===20&&now.every((v,i)=>v&&v!==previous[i])){
        result.allPreviewMs=Date.now()-stopped
        break
      }
    } while(Date.now()-stopped<10000)
    await page.screenshot({path:dir+'/restored.jpg'})
    if(result.runtime===200){
      const tiles=page.locator('article[data-source-id]')
      const a=await tiles.first().boundingBox(), b=await tiles.nth(1).boundingBox()
      await page.keyboard.down('Shift')
      await page.mouse.move(a.x+a.width/2,a.y+a.height/2)
      await page.mouse.down()
      await page.mouse.move(b.x+b.width/2,b.y+b.height/2+20,{steps:10})
      await page.mouse.up()
      await page.keyboard.up('Shift')
      result.selected=await page.locator('article[data-selected=true]').count()
      if(result.selected===2){
        await button('Сгруппировать').click()
        result.group=await page.locator('article[data-group]').count()
        await button('Разгруппировать').click()
        result.ungroup=await page.locator('article[data-group]').count()
        await button('Удалить выбранные источники').click()
        result.remaining=await tiles.count()
      }
      await tiles.first().dragTo(tiles.nth(2),{targetPosition:{x:12,y:70}})
      result.order=await tiles.evaluateAll(nodes=>nodes.map(n=>n.dataset.sourceId))
      await tiles.first().hover()
      await tiles.first().getByLabel('На весь экран',{exact:true}).click()
      await delay(400)
      result.fullscreen=await page.evaluate(()=>!!document.fullscreenElement)
      if(result.fullscreen) await page.evaluate(()=>document.exitFullscreen())
      await page.setViewportSize({width:850,height:650})
      await delay(500)
      await page.screenshot({path:dir+'/compact.jpg'})
      await page.reload({waitUntil:'domcontentloaded'})
      await button('Локальное видео').click()
      const clip=dir+'/sample.mp4'
      require('node:child_process').execFileSync(python,['-c',`import av,numpy as np,sys
with av.open(sys.argv[1],'w') as f:
 s=f.add_stream('libx264',rate=10)
 s.width,s.height=320,180
 for i in range(40):
  f.mux(s.encode(av.VideoFrame.from_ndarray(np.full((180,320,3),i*5,np.uint8),format='rgb24')))
 f.mux(s.encode())`,clip],{windowsHide:true})
      await page.locator('input[type=file]').setInputFiles(clip)
      await button('Запустить анализ').click()
      await page.getByText('Лица не обнаружены',{exact:true}).first().waitFor()
      await page.locator('video').evaluate(video=>video.pause())
      const seek=page.getByLabel('Позиция видео')
      await seek.press('Home')
      await seek.press('ArrowRight')
      const volume=page.getByLabel('Громкость',{exact:true})
      await volume.press('End')
      await volume.press('ArrowLeft')
      result.mp4=await page.locator('video').evaluate(v=>({time:v.currentTime,duration:v.duration,volume:v.volume,muted:v.muted}))
      assert.ok(Math.abs(result.mp4.time-0.01)<0.001 && result.mp4.duration===4, 'Клавиши не изменили позицию видео')
      assert.ok(Math.abs(result.mp4.volume-0.99)<0.001 && !result.mp4.muted, 'Клавиши не изменили громкость')
      // На записи с возрастающей яркостью различим соседние кадры даже при лимите 1 FPS.
      await page.evaluate(()=>localStorage.setItem('facemonitor.settings', JSON.stringify({
        fps:1,limitPreview:true,model:'afew',device:'cpu',
      })))
      await page.reload({waitUntil:'domcontentloaded'})
      await button('Локальное видео').click()
      await page.locator('input[type=file]').setInputFiles(clip)
      await page.waitForFunction(()=>document.querySelector('video')?.currentTime>0.55)
      const readFrame=()=>page.locator('video').evaluate(async video=>{
        await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
        const canvas=document.querySelector('canvas.sampled-video')
        const reference=document.createElement('canvas')
        reference.width=reference.height=1
        const source=reference.getContext('2d')
        source.drawImage(video,0,0,1,1)
        return {time:video.currentTime,source:source.getImageData(0,0,1,1).data[0],
          displayed:canvas.getContext('2d').getImageData(0,0,1,1).data[0]}
      })
      await page.locator('video').evaluate(video=>video.pause())
      result.sampled=await readFrame()
      await page.locator('video').evaluate(video=>video.play())
      await page.waitForFunction(()=>document.querySelector('video')?.ended)
      result.ended=await readFrame()
      // В одной порции NDJSON за корректными ответами следует ошибочная метка или некорректная рамка.
      const face={trackId:1,expression:'happiness',box:[0,0,0.3,0.4]}
      const frame={type:'frame',time:0,faces:[face],sourceFps:10,analysisFps:1}
      result.invalidEvents=[]
      for (const bad of [{expression:'unknown'},{box:[0.8,0,0.4,0.4]},{box:[0,0,0,0.4]}]) {
        const n=result.invalidEvents.length+1
        const valid=Array.from({length:n},(_,time)=>({...frame,time}))
        const invalid={...frame,time:n,faces:[{...face,...bad}]}
        await page.route(url=>url.pathname==='/api/analysis/file',route=>route.fulfill({
          contentType:'application/x-ndjson',
          body:[...valid,invalid,{type:'done'}].map(item=>JSON.stringify(item)+'\n').join(''),
        }),{times:1})
        await button('Запустить анализ').click()
        await page.waitForFunction(count=>Number(document.querySelector('.expression-distribution span')?.style.flexGrow)===count,n)
        await page.getByText('Некорректный ответ сервиса анализа MP4.').waitFor()
        const counts=await page.locator('.expression-distribution span').evaluateAll(nodes=>
          nodes.map(node=>[node.dataset.expression,Number(node.style.flexGrow)]))
        assert.deepEqual(counts,[['happiness',n]])
        result.invalidEvents.push({bad,counts})
      }
      // Для камеры обычный ответ MP4 недопустим. После ошибки должны вернуться реальные JPEG.
      // Playwright подключает перехват WebSocket при создании следующего документа.
      let replaceNext=false
      await page.routeWebSocket('**/api/ws/mjpeg',socket=>{
        if(!replaceNext) return socket.connectToServer()
        replaceNext=false
        socket.onMessage(body=>{
          result.invalidCameraInjected=!JSON.parse(body).previewOnly
          socket.send(JSON.stringify(frame))
        })
      })
      await page.reload({waitUntil:'domcontentloaded',timeout:45000})
      await button('Онлайн-поток').click()
      await page.locator('#stream-url').fill('http://127.0.0.1:8765/2.mjpg')
      await button('Подключить').click()
      await page.waitForFunction(()=>document.querySelector('img.mjpeg-preview')?.naturalWidth>0)
      replaceNext=true
      await button('Запустить анализ').click()
      await page.getByText('Некорректный ответ сервиса MJPEG.').waitFor()
      assert.equal(result.invalidCameraInjected,true)
      await page.waitForFunction(()=>document.querySelector('img.mjpeg-preview')?.naturalWidth>0)
      assert.equal(await page.locator('.expression-distribution').count(),0)
      result.previewAfterInvalidEvent=true
      await page.goto('about:blank')
      fs.unlinkSync(clip)
    }
    for (const n of [0,1,2,4,9,20]) assert.equal(result.views[n].changed,n)
    assert.deepEqual([result.runtime,result.selected,result.group,result.ungroup,result.remaining,result.fullscreen],[200,2,2,0,18,true])
    assert.notEqual(result.order[0],'3')
    assert.ok(result.disconnectMs!==null&&result.recoveredMs!==null&&result.neighbor>0&&result.allPreviewMs<=10000)
    for (const sample of [result.sampled,result.ended]) {
      assert.ok(sample.source>0 && Math.abs(sample.source-sample.displayed)<=1, 'Кадр на холсте отстаёт от плеера')
    }
    assert.deepEqual(result.errors,[])
    assert.ok(result.fps.every(f=>f>0) && result.views.steady.changed===20, 'Остановилось обновление одной из камер')
    result.passed=true
  } catch(error) {
    result.errors.push(error.message)
    throw error
  } finally {
    await browser.close()
    fs.writeFileSync(dir+'/result.json',JSON.stringify(result,null,2),{flag:'wx'})
  }
}
run().catch(e=>{console.error(e);process.exitCode=1}).finally(cleanup)


