from setuptools import find_packages, setup

setup(
      name='AVIH_attack',
      version='0.1',
      description='Reconstruction attack against AVIH (AgeDB-30)',
      url='https://github.com/jonggyujang0123/Hiding_person',
      author='jonggyujang0123',
      packages=['dataloader', 'model', 'tools', 'face'],
      python_requires = '>=3.6'
      )
