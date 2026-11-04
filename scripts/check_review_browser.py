"""Native Chromium mouse/number-field checks. Run from project root; user data is temporary."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import platform
import re
from playwright.sync_api import sync_playwright,expect
from .check_review_api import server,TEXT

def choose(page,element,text):
    box=page.locator(element+' input');box.click();box.fill(text)
    page.get_by_role('option').filter(has_text=text).first.click()

def native_select(page,start,end):
    box=page.locator('#review-original-text textarea');box.scroll_into_view_if_needed()
    points=box.evaluate('''(el, offsets) => {
      const style=getComputedStyle(el), rect=el.getBoundingClientRect();
      const canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');ctx.font=style.font;
      return offsets.map(i=>{const lines=el.value.slice(0,i).split('\\n');return {
        x:rect.left+parseFloat(style.borderLeftWidth)+parseFloat(style.paddingLeft)+ctx.measureText(lines.at(-1)).width,
        y:rect.top+parseFloat(style.borderTopWidth)+parseFloat(style.paddingTop)+(lines.length-.5)*parseFloat(style.lineHeight)
      };});
    }''',[start,end])
    page.mouse.move(points[0]['x'],points[0]['y']);page.mouse.down()
    page.mouse.move(points[1]['x'],points[1]['y'],steps=12);page.mouse.up()

def expect_kind_text(page,label,text):
    # Overlapping spans split the visual into several colored pieces.
    page.wait_for_function("([label,text]) => Array.from(document.querySelectorAll('#review-proposal-visual span[title]')).filter(e=>e.title.split('、').includes(label)).map(e=>e.textContent).join('')===text",arg=[label,text],timeout=30000)

def check():
    output=Path(os.environ.get('REVIEW_TEST_OUTPUT','outputs/review_browser_check'));output.mkdir(parents=True,exist_ok=True)
    errors=[]
    with server(7869) as (base,store,task,work),sync_playwright() as p:
        browser=p.chromium.launch(headless=True,args=['--no-sandbox'])
        context=browser.new_context(viewport={'width':1440,'height':1100},locale='zh-CN')
        page=context.new_page();page.on('pageerror',lambda e:errors.append(str(e)))
        try:
            page.goto(base,wait_until='domcontentloaded')
            page.get_by_role('tab',name='错误复核',exact=True).click()
            page.get_by_text('导入复核项与格式示例',exact=True).click()
            page.locator('#review-import-file input[type=file]').set_input_files(str(Path('examples/review_demo.json').resolve()))
            page.locator('#review-import').click()
            expect(page.get_by_text('已处理 3 条导入记录',exact=False)).to_be_visible(timeout=30000)
            page.get_by_text('导入复核项与格式示例',exact=True).click()
            choose(page,'#review-task-picker','😀')
            page.locator('#review-load').click()
            expect(page.locator('#review-original-text textarea')).to_have_value(TEXT.replace('\r\n','\n'),timeout=30000)
            original=store.get(task)
            assert page.locator('#review-original-text textarea').evaluate('(e)=>e.readOnly && !e.disabled')
            native_select(page,2,4)
            expect(page.locator('#review-start input')).to_have_value('1',timeout=30000)
            expect(page.locator('#review-end input')).to_have_value('2')
            page.locator('#review-add').click()
            expect(page.locator('#review-editor-notice')).to_contain_text('草稿已修改',timeout=30000)
            native_select(page,7,9)
            expect(page.locator('#review-start input')).to_have_value('7',timeout=30000)
            expect(page.locator('#review-end input')).to_have_value('8')
            page.locator('#review-add').click()
            expect(page.locator('#review-entity-table')).to_contain_text('7',timeout=30000)
            # Same span, second class: overlapping entities remain separate.
            page.locator('#review-start input').fill('1');page.locator('#review-end input').fill('2')
            choose(page,'#review-kind','身体');page.locator('#review-add').click()
            expect(page.locator('#review-proposal-visual [style*="linear-gradient"]')).to_have_count(1,timeout=30000)
            page.locator('#review-entity-table tbody tr').filter(has_text='7').first.locator('td').first.click()
            expect(page.locator('#review-start input')).to_have_value('7',timeout=30000)
            choose(page,'#review-kind','科室')
            # Deliberately click immediately after fast fills to test Number debouncing.
            page.locator('#review-start input').fill('5');page.locator('#review-end input').fill('6')
            page.locator('#review-update').click()
            expect(page.locator('#review-proposal-visual span[title="科室"]')).to_have_text('内科',timeout=30000)
            page.locator('#review-entity-table tbody tr').filter(has_text='内科').first.locator('td').first.click()
            expect(page.locator('#review-entity-picker input')).to_have_value(re.compile('内科'),timeout=30000)
            page.get_by_role('button',name='终点 +1',exact=True).click()
            expect(page.locator('#review-end input')).to_have_value('7')
            page.locator('#review-update').click()
            expect_kind_text(page,'科室','内科腹')
            page.locator('#review-undo').click()
            expect(page.locator('#review-proposal-visual span[title="科室"]')).to_have_text('内科',timeout=30000)
            page.locator('#review-redo').click()
            expect_kind_text(page,'科室','内科腹')
            page.locator('#review-note textarea').fill('浏览器草稿')
            page.locator('#review-save-draft').click()
            expect(page.locator('#review-editor-notice')).to_contain_text('草稿已保存',timeout=30000)
            assert store.get(task)['status']=='pending'
            page.locator('#review-note textarea').fill('未保存备注')
            choose(page,'#review-task-picker','血常规检查')
            page.locator('#review-load').click()
            expect(page.locator('#review-editor-notice')).to_contain_text('未保存',timeout=30000)
            expect(page.locator('#review-original-text textarea')).to_have_value(TEXT.replace('\r\n','\n'))
            page.locator('#review-discard').click()
            expect(page.locator('#review-note textarea')).to_have_value('浏览器草稿',timeout=30000)
            # Picker points elsewhere; save still belongs to the loaded task.
            page.locator('#review-save').click()
            expect(page.locator('#review-editor-notice')).to_contain_text('已保存并标记已复核',timeout=30000)
            assert store.get(task)['status']=='reviewed'
            page.locator('#review-save-next').click()
            expect(page.locator('#review-editor-notice')).to_contain_text('已保存并载入下一',timeout=30000)
            assert page.locator('#review-original-text textarea').input_value()!=TEXT.replace('\r\n','\n')
            saved=store.get(task)
            assert saved['prediction']==original['prediction'] and saved['reference']==original['reference']
            assert not errors,errors
            page.locator('#review-original-text').scroll_into_view_if_needed()
            page.screenshot(path=str(output/'review_workbench.png'),full_page=True)
            return {'checked_at':datetime.now(timezone.utc).isoformat(),'platform':platform.platform(),'python':platform.python_version(),
                'browser':'Chromium '+browser.version,'viewport':[1440,1100],'native_mouse_text_selection':True,
                'keyboard_selection_tested':False,'windows_tested':platform.system()=='Windows','mobile_tested':False,
                'import_demo_records':True,'repeated_utf16_crlf_selection':True,'overlapping_entities':True,
                'row_selection':True,'fast_number_commit':True,'boundary_nudge':True,'undo_redo':True,
                'pending_draft_saved':True,'dirty_navigation_blocked':True,'save_loaded_task_with_different_picker':True,
                'save_next_pending':True,'originals_preserved':True,'javascript_errors':errors,
                'fixtures':'Synthetic records only; no real human review counted.'}
        except Exception:
            page.screenshot(path=str(output/'failure.png'),full_page=True)
            (output/'failure.html').write_text(page.content(),encoding='utf-8')
            raise
        finally:browser.close()

if __name__=='__main__':
    result=check()
    Path('reports/browser_review_phase6.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
