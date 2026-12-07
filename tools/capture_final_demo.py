"""Integration screenshot of a real upload to the local six-model API."""
from pathlib import Path
import argparse, functools, http.server, json, os, sys, threading, time, urllib.request
import pandas as pd
import uvicorn
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--chromium',required=True)
    a=p.parse_args()
    os.chdir(ROOT)
    os.environ['MODEL_DIR']=str(ROOT/'progress3_403030/results_v4_baseline')
    handler=functools.partial(http.server.SimpleHTTPRequestHandler,directory=str(ROOT/'demo/frontend'))
    server=http.server.ThreadingHTTPServer(('127.0.0.1',15173),handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    threading.Thread(target=lambda:uvicorn.run('demo.backend.app:app',host='127.0.0.1',port=18000,log_level='error'),daemon=True).start()
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen('http://127.0.0.1:18000/health'))['ok']:break
        except Exception:time.sleep(.25)
    else:raise RuntimeError('API not ready')
    row=pd.read_csv(ROOT/'data/comvis_dataset_v4/splits/val.csv').query("class_name=='normal'").iloc[0]
    with sync_playwright() as engine:
        browser=engine.chromium.launch(executable_path=a.chromium,args=['--no-sandbox'])
        page=browser.new_page(viewport={'width':1440,'height':1100},device_scale_factor=1)
        page.add_init_script("window.API_URL='http://127.0.0.1:18000';window.pageCLS=0;new PerformanceObserver(l=>l.getEntries().forEach(e=>{if(!e.hadRecentInput)window.pageCLS+=e.value})).observe({type:'layout-shift',buffered:true})")
        failures=[];page.on('response',lambda r:failures.append({'url':r.url,'status':r.status}) if r.status>=400 else None)
        page.goto('http://127.0.0.1:15173',wait_until='networkidle')
        page.emulate_media(reduced_motion='reduce')
        page.locator('#file').set_input_files(str(ROOT/'data/comvis_dataset_v4'/row.image_path))
        page.wait_for_function("document.querySelectorAll('#out .m').length===6",timeout=30000)
        page.locator('#demo').screenshot(path=str(ROOT/'docs/laporan_final/figures/demo_screenshot.png'))
        info={'screenshot_image':str(row.source_filename),'model_panels':page.locator('#out .m').count(),
              'canvas_visible':page.locator('#view').is_visible(),'status':page.locator('#status').inner_text(),
              'desktop_overflow':page.evaluate('document.documentElement.scrollWidth>innerWidth'),
              'layout_shift_during_session':page.evaluate('window.pageCLS')}
        page.set_viewport_size({'width':390,'height':844})
        page.screenshot(path=str(ROOT/'build/demo_mobile.png'),full_page=True)
        info['mobile_overflow']=page.evaluate('document.documentElement.scrollWidth>innerWidth')
        info['failed_http_responses']=failures
        if failures or info['desktop_overflow'] or info['mobile_overflow']:raise AssertionError(info)
        (ROOT/'docs/final_verification/browser.json').write_text(json.dumps(info,indent=2)+'\n')
        print(info);browser.close()


if __name__=='__main__':main()
