"""提供含地质语义族的词项先验。"""

FAMILIES = {'clay': 'material', 'gravel': 'material', 'silt': 'material',
            'core': 'sample', 'matrix': 'sample', 'metre': 'unit', 'm': 'unit', 'cm': 'unit'}

def family(term):
    return FAMILIES.get(term, 'other')
