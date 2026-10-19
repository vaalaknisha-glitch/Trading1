"""Small Windows launcher. Credentials live in memory and go only to Binance signed GETs."""
import asyncio
import json
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox, ttk
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/ada_bot/binance_paper'

def launch(module,*args):
    DATA.mkdir(parents=True,exist_ok=True)
    python=ROOT/'.venv/Scripts/python.exe'
    name=module.replace('.','_')
    with (DATA/(name+'.log')).open('ab') as log:
        return subprocess.Popen([str(python),'-m',module,*args],cwd=ROOT,stdout=log,stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)

def reachable(url):
    try:
        with urlopen(url,timeout=.6) as r:return r.status==200
    except Exception:return False

def runner_running():
    path=DATA/'runner.lock'
    if not path.exists():return False
    if sys.platform!='win32':return False
    import msvcrt
    with path.open('r+b') as handle:
        try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:return True
        msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
        return False

def entry_shortcut(event):
    """Windows virtual key codes stay the same in English and Russian layouts."""
    if not event.state & 0x4 or event.state & 0x20000:
        return  # Do not intercept ordinary typing or AltGr.
    key = ({65:'a',67:'c',86:'v',88:'x'}.get(event.keycode)
           if sys.platform=='win32' else event.keysym.lower())
    if key=='a':
        event.widget.selection_range(0,tk.END)
        event.widget.icursor(tk.END)
    elif key in {'c','v','x'}:
        event.widget.event_generate({'c':'<<Copy>>','v':'<<Paste>>','x':'<<Cut>>'}[key])
    else:return
    return 'break'  # Prevent the class binding from pasting twice.

def configure_entry(entry):
    entry.bind('<Control-KeyPress>',entry_shortcut)
    menu=tk.Menu(entry,tearoff=False)
    for label,action in [('Вставить','<<Paste>>'),('Копировать','<<Copy>>'),('Вырезать','<<Cut>>')]:
        menu.add_command(label=label,command=lambda a=action:entry.event_generate(a))
    menu.add_separator()
    menu.add_command(label='Выделить всё',command=lambda:entry.selection_range(0,tk.END))
    def popup(event):
        entry.focus_set()
        try:menu.tk_popup(event.x_root,event.y_root)
        finally:menu.grab_release()
        return 'break'
    entry.bind('<Button-3>',popup)

class Window:
    def __init__(self,root):
        self.root=root;self.messages=queue.Queue();self.checking=False
        root.title('TradeGuard · ADA · Binance');root.geometry('700x790');root.minsize(640,750)
        root.configure(bg='#101720')
        style=ttk.Style();style.theme_use('clam')
        style.configure('.',background='#101720',foreground='#e5edf5',font=('Segoe UI',10))
        style.configure('TButton',padding=9,background='#24384a')
        style.map('TButton',background=[('active','#365570')])
        style.configure('TEntry',fieldbackground='#203040',foreground='#ffffff')
        frame=ttk.Frame(root,padding=22);frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='TRADEGUARD  /  ADAUSDT',font=('Segoe UI',18,'bold')).pack(anchor='w')
        ttk.Label(frame,text='Binance USDT-M · LONG · экспериментальная стратегия').pack(anchor='w',pady=(3,14))
        self.state=ttk.Label(frame,text='Загрузка состояния…',wraplength=590);self.state.pack(anchor='w',pady=5)
        buttons=ttk.Frame(frame);buttons.pack(fill='x',pady=10)
        for i,(label,action) in enumerate([
            ('▶ Виртуальная торговля',self.start_paper),('Ⅱ Пауза новых входов',self.pause),
            ('Реальная торговля — недоступна',self.real),('Статистика виртуального бота',self.dashboard),
            ('График Binance ADA',self.chart),('Исторические тесты / график Bybit',self.history),
            ('Настройки текущего бота',self.settings),('Отчёт последнего теста Binance',self.replay_report)]):
            ttk.Button(buttons,text=label,command=action).grid(row=i//2,column=i%2,sticky='ew',padx=3,pady=4)
        buttons.columnconfigure(0,weight=1);buttons.columnconfigure(1,weight=1)
        replay_row=ttk.Frame(frame);replay_row.pack(fill='x',pady=5)
        ttk.Label(replay_row,text='Исторический тест Binance, дней: ').pack(side='left')
        self.replay_days=tk.StringVar(value='365')
        ttk.Combobox(replay_row,textvariable=self.replay_days,values=['7','30','90','365'],state='readonly',width=6).pack(side='left')
        ttk.Button(replay_row,text='Запустить тест',command=self.replay).pack(side='right')
        self.replay_process=None
        self.replay_state=ttk.Label(frame,text='Тест использует публичные данные, ключ не нужен.',wraplength=640)
        self.replay_state.pack(anchor='w')
        self.learning_process=None
        learning_row=ttk.Frame(frame);learning_row.pack(fill='x',pady=4)
        ttk.Button(learning_row,text='Обучить модели объёма (2/4/6 ч)',command=self.learn).pack(side='left')
        ttk.Button(learning_row,text='Отчёт обучения',command=self.learning_report).pack(side='right')
        ttk.Separator(frame).pack(fill='x',pady=12)
        ttk.Label(frame,text='Новый ключ Binance — только локальный ввод',font=('Segoe UI',11,'bold')).pack(anchor='w')
        ttk.Label(frame,text='Ключи не сохраняются на диск. Проверка не отправляет ордера.',wraplength=590).pack(anchor='w',pady=4)
        self.key=tk.StringVar();self.secret=tk.StringVar()
        for label,var in [('API Key',self.key),('API Secret',self.secret)]:
            ttk.Label(frame,text=label).pack(anchor='w',pady=(5,0))
            entry=ttk.Entry(frame,textvariable=var,show='•')
            configure_entry(entry)
            entry.pack(fill='x')
        row=ttk.Frame(frame);row.pack(fill='x',pady=9)
        self.check_button=ttk.Button(row,text='Проверить доступ Binance',command=self.check);self.check_button.pack(side='left')
        ttk.Button(row,text='Очистить поля',command=self.clear).pack(side='right')
        self.key_state=ttk.Label(frame,text='Ключ не проверен.',wraplength=590);self.key_state.pack(anchor='w')
        ttk.Label(frame,text='Комиссии PAPER: тейкер 0,05% / мейкер 0,02% за сторону.\n'
                  'Текущий PAPER исполняет как тейкер. Funding пока не учитывается.\n'
                  'Бот не обучается сам: правила фиксированы, прибыльность не доказана.',
                  wraplength=590).pack(anchor='w',pady=15)
        root.protocol('WM_DELETE_WINDOW',self.close);root.after(100,self.poll)

    def clear(self):self.key.set('');self.secret.set('')
    def close(self):self.clear();self.root.destroy()
    def status(self):
        try:return json.loads((DATA/'status.json').read_text(encoding='utf-8'))
        except Exception:return {}
    def start_paper(self):
        DATA.mkdir(parents=True,exist_ok=True)
        (DATA/'PAUSE').unlink(missing_ok=True)
        if not runner_running():launch('backend.ada_bot','--exchange','binance')
        self.state.configure(text='Запуск / возобновление Binance PAPER…')
    def pause(self):
        DATA.mkdir(parents=True,exist_ok=True);(DATA/'PAUSE').touch()
        self.state.configure(text='Новые входы приостановлены. Открытая PAPER-позиция продолжает сопровождаться.')
    def real(self):
        messagebox.showinfo('Реальный режим Binance',
            'Существующий реальный исполнитель — для Bybit.\n\n'
            'Binance-исполнитель ещё не перенесён и не проверен. Эта кнопка НЕ запускает Bybit '
            'и не отправляет заявки. Виртуальная торговля уже использует Binance.',parent=self.root)
    def ensure_dashboard(self):
        if not reachable('http://127.0.0.1:8767/status'):
            launch('uvicorn','backend.ada_bot.dashboard:app','--host','127.0.0.1','--port','8767')
    def open_page(self,url):
        self.ensure_dashboard();self.root.after(1200,lambda:webbrowser.open(url))
    def dashboard(self):self.open_page('http://127.0.0.1:8767/?exchange=binance')
    def chart(self):self.open_page('http://127.0.0.1:8767/binance-chart')
    def settings(self):
        from dataclasses import asdict
        from .backtest import config
        from tkinter.scrolledtext import ScrolledText
        window=tk.Toplevel(self.root);window.title('Настройки Binance PAPER — просмотр');window.geometry('650x600')
        view=ScrolledText(window,wrap='word',font=('Segoe UI',11));view.pack(fill='both',expand=True)
        view.insert('end','Текущие параметры (только просмотр):\n\n'+json.dumps(asdict(config()),ensure_ascii=False,indent=2)+
            '\n\nВход: EMA20 > EMA50 и close > EMA20 на 15m; возврат выше EMA20 на 5m; '
            'рост RSI и MACD histogram; RVOL ≥ 1; удаление от EMA20 ≤ 1 ATR.\n'
            'Начальный стоп: min(low последних 6 свечей − 0.2 ATR, close − 1.5 ATR).\n'
            'После +1R: трейлинг 2 ATR; при RVOL < 1 — 1.5 ATR. Стоп только повышается.\n'
            'Ослабление после 2 ч: close < EMA20 и падение MACD histogram. Предел 6 ч.\n'
            'Тейкер 0.05% за сторону; maker 0.02% в текущем PAPER не применяется.\n'
            'Модель не обучается. Параметры историческим тестом не меняются.')
        view.configure(state='disabled')
    def replay(self):
        if self.replay_process and self.replay_process.poll() is None:
            self.replay_state.configure(text='Тест уже выполняется.');return
        self.replay_process=launch('backend.ada_bot.backtest','--days',self.replay_days.get())
        self.replay_state.configure(text='Загрузка/проверка кеша и прогон. Виртуальная торговля работает отдельно.')
    def replay_report(self):
        path=ROOT/'data/ada_bot/binance_backtests/latest.html'
        if path.exists():webbrowser.open(path.as_uri())
        else:messagebox.showinfo('Отчёт','Завершённого исторического теста пока нет.',parent=self.root)
    def learn(self):
        if self.learning_process and self.learning_process.poll() is None:
            self.replay_state.configure(text='Обучение уже выполняется.');return
        self.learning_process=launch('backend.ada_bot.volume_learning')
        self.replay_state.configure(text='Обучение на истории Binance. Онлайн-бот автоматически не заменяется.')
    def learning_report(self):
        path=ROOT/'data/ada_bot/volume_learning/latest.json'
        if not path.exists():
            messagebox.showinfo('Обучение','Завершённого обучения пока нет.',parent=self.root);return
        from tkinter.scrolledtext import ScrolledText
        window=tk.Toplevel(self.root);window.title('Обучаемые модели — исследовательский отчёт');window.geometry('800x650')
        text=ScrolledText(window,wrap='word');text.pack(fill='both',expand=True)
        text.insert('end',path.read_text(encoding='utf-8'));text.configure(state='disabled')
    def history(self):
        # Existing saved research, not a new Binance backtest.
        path=ROOT/'data/opportunity_miner/long_move_anatomy/viewer.html'
        if path.exists():webbrowser.open(path.as_uri())
        else:messagebox.showerror('Нет файла','Исторический отчёт не найден.',parent=self.root)
    def check(self):
        if self.checking:return
        key,secret=self.key.get().strip(),self.secret.get().strip()
        if not key or not secret:
            self.key_state.configure(text='Введите API Key и API Secret.');return
        self.checking=True;self.check_button.configure(state='disabled')
        self.key_state.configure(text='Проверяю read-only запросами…')
        def worker():
            try:
                from .feeds import check_binance_key
                result=asyncio.run(check_binance_key(key,secret))
                text=f"Доступ подтверждён. canTrade: {result['can_trade']}. Тейкер {result['taker']*100:.4f}%, мейкер {result['maker']*100:.4f}%. Ордеров не отправлено."
            except Exception:text='Доступ не подтверждён. Проверьте ключ, права USDT-M, IP и доступность Binance.'
            self.messages.put(text)
        threading.Thread(target=worker,daemon=True).start()
    def poll(self):
        if self.learning_process and self.learning_process.poll() is not None:
            self.replay_state.configure(text='Обучение завершено: откройте отчёт. Модели не включены в торговлю.' if self.learning_process.returncode==0 else
                'Обучение не завершено: проверьте backend_ada_bot_volume_learning.log.')
            self.learning_process=None
        if self.replay_process and self.replay_process.poll() is not None:
            self.replay_state.configure(text='Тест завершён — откройте отчёт.' if self.replay_process.returncode==0 else
                'Тест не завершён: проверьте backend_ada_bot_backtest.log (возможно, другой прогон уже запущен).')
            self.replay_process=None
        while not self.messages.empty():
            self.key_state.configure(text=self.messages.get());self.checking=False;self.check_button.configure(state='normal')
        s=self.status();fresh=time.time()-s.get('updated',0)<15
        if fresh:
            self.state.configure(text=f"Binance PAPER: {s.get('connection','—')} · закрыто {s.get('trades',0)} · "
                f"позиция {'открыта' if s.get('position') else 'нет'}"+(' · ПАУЗА входов' if (DATA/'PAUSE').exists() else ''))
        else:self.state.configure(text='Binance PAPER не запущен или нет свежего состояния.')
        self.root.after(1500,self.poll)

def main():
    root=tk.Tk();Window(root);root.mainloop()

if __name__=='__main__':main()
