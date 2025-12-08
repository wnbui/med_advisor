from __future__ import annotations
import os, tkinter as tk
from tkinter import ttk, messagebox
from .engine.data import load_dataset
from .engine.model import NaiveBayesDiag
from .engine.explain import symptom_contributions

DISCLAIMER = 'Educational tool only — not medical advice.'

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Medical Diagnosis Advisor')
        self.geometry('900x800')
        self.resizable(False, False)

        here = os.path.dirname(__file__)
        ds_path = os.path.join(here, 'data', 'dataset.json')
        self.symptoms, self.diseases = load_dataset(ds_path)
        self.model = NaiveBayesDiag(self.symptoms, self.diseases, laplace=1e-3)

        # Keep a master copy of all symptoms for filtering
        self.all_symptoms = list(self.symptoms)

        # Tk vars and widgets for each symptom
        self.vars: dict[str, tk.BooleanVar] = {}
        self.symptom_widgets: dict[str, ttk.Checkbutton] = {}

        self._build_ui()

    def _build_ui(self):
        frm = ttk.Frame(self, padding=12)
        frm.pack(fill='both', expand=True)

        # Search / filter row
        top_row = ttk.Frame(frm)
        top_row.grid(row=0, column=0, sticky='ew')
        top_row.columnconfigure(1, weight=1)

        ttk.Label(
            top_row,
            text='Filter symptoms:',
            font=('Segoe UI', 10, 'bold')
        ).grid(row=0, column=0, sticky='w', padx=(0, 8))

        self.search_var = tk.StringVar()
        search_entry = ttk.Entry(top_row, textvariable=self.search_var)
        search_entry.grid(row=0, column=1, sticky='ew')
        search_entry.bind('<KeyRelease>', self.on_search_change)

        ttk.Label(
            top_row,
            text='(type to filter, e.g., "fever", "rash")',
            foreground='#666'
        ).grid(row=1, column=0, columnspan=2, sticky='w', pady=(2, 8))

        # Symptom label
        ttk.Label(
            frm,
            text='Select symptoms (check all that apply):',
            font=('Segoe UI', 11, 'bold')
        ).grid(row=1, column=0, sticky='w')

        # Symptom grid
        sym_outer = ttk.Frame(frm)
        sym_outer.grid(row=2, column=0, sticky='nsew')
        frm.rowconfigure(2, weight=1)
        frm.columnconfigure(0, weight=1)

        # Scrollable area
        canvas = tk.Canvas(sym_outer, highlightthickness=0)
        scroll_y = ttk.Scrollbar(sym_outer, orient='vertical', command=canvas.yview)
        self.sym_frame = ttk.Frame(canvas)

        self.sym_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=self.sym_frame, anchor="nw")
        canvas.configure(yscrollcommand=scroll_y.set)

        canvas.grid(row=0, column=0, sticky='nsew')
        scroll_y.grid(row=0, column=1, sticky='ns')
        sym_outer.rowconfigure(0, weight=1)
        sym_outer.columnconfigure(0, weight=1)

        # Create the checkbuttons for all symptoms
        self._populate_symptom_grid()

        btn_frame = ttk.Frame(frm)
        btn_frame.grid(row=3, column=0, sticky='w', pady=10)
        ttk.Button(btn_frame, text='Diagnose', command=self.on_diag).grid(row=0, column=0, padx=4)
        ttk.Button(btn_frame, text='Clear', command=self.on_clear).grid(row=0, column=1, padx=4)

        # Results tree
        self.tree = ttk.Treeview(frm, columns=('disease', 'prob'), show='headings', height=6)
        self.tree.heading('disease', text='Condition')
        self.tree.heading('prob', text='Probability')
        self.tree.column('disease', width=500, anchor='w')
        self.tree.column('prob', width=120, anchor='center')
        self.tree.grid(row=4, column=0, sticky='nsew', pady=(10, 0))

        # Explanation
        ttk.Label(
            frm,
            text='Explanation (top condition):',
            font=('Segoe UI', 11, 'bold')
        ).grid(row=5, column=0, sticky='w', pady=(12, 0))

        self.txt = tk.Text(frm, height=10, width=90)
        self.txt.grid(row=6, column=0, sticky='nsew')
        self.txt.insert('1.0', DISCLAIMER)

        frm.rowconfigure(4, weight=0)
        frm.rowconfigure(6, weight=1)
        frm.columnconfigure(0, weight=1)

        # Footer
        ttk.Label(frm, text=DISCLAIMER, foreground='#666').grid(row=7, column=0, sticky='w', pady=6)

    def _populate_symptom_grid(self):
        """Create checkbuttons for all symptoms and store widgets."""
        for child in self.sym_frame.winfo_children():
            child.destroy()

        self.vars.clear()
        self.symptom_widgets.clear()

        cols = 3
        for i, s in enumerate(self.all_symptoms):
            var = tk.BooleanVar(value=False)
            self.vars[s] = var
            r, c = divmod(i, cols)
            cb = ttk.Checkbutton(
                self.sym_frame,
                text=s.replace('_', ' '),
                variable=var
            )
            cb.grid(row=r, column=c, sticky='w', padx=8, pady=4)
            self.symptom_widgets[s] = cb

    def on_search_change(self, event=None):
        """Filter visible symptoms based on search text."""
        query = self.search_var.get().strip().lower()

        for s, cb in self.symptom_widgets.items():
            label = s.replace('_', ' ').lower()
            if query == '' or query in label:
                cb.grid()
            else:
                cb.grid_remove()

    def on_clear(self):
        for v in self.vars.values():
            v.set(False)
        self.tree.delete(*self.tree.get_children())
        self.txt.delete('1.0', 'end')
        self.txt.insert('1.0', DISCLAIMER)
        # Clear search and show everything again
        self.search_var.set('')
        self.on_search_change()

    def on_diag(self):
        present = [s for s, v in self.vars.items() if v.get()]
        absent = [s for s in self.all_symptoms if s not in present]
        if not present:
            if not messagebox.askyesno('No symptoms selected', 'Proceed with no symptoms?'):
                return

        top = self.model.topk(present, absent, k=5)
        self.tree.delete(*self.tree.get_children())
        for name, p in top:
            self.tree.insert('', 'end', values=(name, f'{p:.2f}'))

        self.txt.delete('1.0', 'end')
        if top:
            name, prob = top[0]
            info = self.diseases[name]
            contr = symptom_contributions(info, present, absent)
            lines = [f'Top condition: {name} ({prob:.2f})', '', 'Why this condition?']
            # show present-positive and absent-positive contributors
            for s in present:
                if s in contr:
                    lines.append(f'+ {s.replace("_"," ")}: {contr[s]:+.2f}')
            for s in absent:
                if s in contr and contr[s] > 0.5:
                    lines.append(f'(absence) {s.replace("_"," ")}: {contr[s]:+.2f}')
            if len(lines) == 3:
                lines.append('No strong contributors, consider adding more info.')
            self.txt.insert('1.0', '\n'.join(lines))
        else:
            self.txt.insert('1.0', 'No result. Try selecting different symptoms.')

def main():
    app = App()
    app.mainloop()

if __name__ == '__main__':
    main()
