import unittest

from rule_framework import bound_skill_check
from scripts.compile_source_skill_operations import source_operation
from scripts.run_bound_skill_trial import plan_message


class BoundSkillTests(unittest.TestCase):
    def test_complete_skill_reuses_the_topic_self_plan(self):
        row = dict(question='What is the orbital speed?', context='')
        assigned = dict(topic='Orbits', skill={'text': 'Compare period and axis.'},
                        source_operation={'expression': 'a**3/T**2'})
        self.assertEqual(plan_message(row, 'skill', assigned), plan_message(row, 'topic', assigned))
        self.assertNotEqual(plan_message(row, 'topic', assigned), plan_message(row, 'empty', assigned))

    def test_historical_expression_uses_values_from_the_selected_claim(self):
        operation = source_operation(dict(operation='Check the orbit', applies_when='Solar two-body orbit',
                                         criterion='A dimensionless ratio of one', terms=['period', 'axis'],
                                         operands={'a': 'axis in AU', 'T': 'period in years'}, expression='a^3/T^2'))
        value = dict(status='bound', start_line=1, end_line=1, claim='These two values agree',
                     comparison='Substitute into the orbit relation', basis='Both quantities are on line 1',
                     values={'a': '179', 'T': '2533'})
        binding = bound_skill_check.binding(value, ['The period is 2533 years, so a is about 179 AU.'])
        self.assertAlmostEqual(bound_skill_check.execute(operation, binding)['value'], 0.894, places=3)
        self.assertIn('unavailable', bound_skill_check.execute(operation, dict(binding, values={'a': '179'})))
        with self.assertRaises(ValueError):
            bound_skill_check.binding(value, [''])

    def test_greek_operand_is_preserved_by_the_source_compiler(self):
        operation = source_operation(dict(operation='Compute work', applies_when='Kinetic friction',
                                         criterion='Compare to the work stated', terms=['work'],
                                         operands={'μ': 'coefficient', 'N': 'normal force', 's': 'distance'},
                                         expression='-μ*N*s'))
        binding = dict(status='bound', values={'x1': '0.2', 'N': '10', 's': '3'})
        self.assertEqual(bound_skill_check.execute(operation, binding)['value'], -6.0)
