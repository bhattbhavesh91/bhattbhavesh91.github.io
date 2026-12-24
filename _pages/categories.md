---
layout: archive
permalink: /categories/
title: "Posts by Category"
description: "Browse all technical AI, Machine Learning, Generative AI, LLMs, Python, and Data Science tutorials by category."
author_profile: true
---

{% include group-by-array collection=site.posts field="categories" %}

<p class="page__taxonomy">
  {% for category in group_names %}
    {% unless category == "" or category == nil %}
      {% assign posts = group_items[forloop.index0] %}
      <a href="#{{ category | slugify }}" class="page__taxonomy-item">{{ category }} ({{ posts.size }})</a>{% unless forloop.last %} {% endunless %}
    {% endunless %}
  {% endfor %}
</p>

{% for category in group_names %}
  {% unless category == "" or category == nil %}
    {% assign posts = group_items[forloop.index0] %}
    <h2 id="{{ category | slugify }}" class="archive__subtitle">{{ category }}</h2>
    {% for post in posts %}
      {% include archive-single.html %}
    {% endfor %}
  {% endunless %}
{% endfor %}
